/* Zero-dependency multi-threaded CPU checker for TON Vanity addresses.
 * Works on Linux (gcc/clang) and Windows (MinGW gcc / MSVC cl) without
 * external libsodium, openssl, or pthread dependencies.
 */
#include <stdint.h>
#include <string.h>

#ifdef USE_LIBSODIUM
  #include <sodium.h>
#endif

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #define EXPORT __declspec(dllexport)
#else
  #include <pthread.h>
  #define EXPORT
#endif

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

/* ---- SHA-256 ---- */
static const uint32_t K256[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static void sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void sha256_mem(const uint8_t *msg, int len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    int pos = 0;
    while (pos + 64 <= len) {
        sha256_block(st, msg + pos);
        pos += 64;
    }
    uint8_t buf[64];
    memset(buf, 0, 64);
    int rem = len - pos;
    if (rem > 0) memcpy(buf, msg + pos, (size_t)rem);
    buf[rem] = 0x80;
    if (rem >= 56) {
        sha256_block(st, buf);
        memset(buf, 0, 64);
    }
    uint64_t bits = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) buf[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    sha256_block(st, buf);
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)(st[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(st[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(st[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(st[i]);
    }
}

/* ---- SHA-512 (for Ed25519 32-byte seed expansion) ---- */
static const uint64_t K512[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

static void sha512_32(const uint8_t in[32], uint8_t out[64]) {
    uint64_t st[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    uint64_t w[80];
    for (int i = 0; i < 4; i++) {
        w[i] = ((uint64_t)in[i * 8] << 56) | ((uint64_t)in[i * 8 + 1] << 48) |
               ((uint64_t)in[i * 8 + 2] << 40) | ((uint64_t)in[i * 8 + 3] << 32) |
               ((uint64_t)in[i * 8 + 4] << 24) | ((uint64_t)in[i * 8 + 5] << 16) |
               ((uint64_t)in[i * 8 + 6] << 8)  | (uint64_t)in[i * 8 + 7];
    }
    w[4] = 0x8000000000000000ULL;
    for (int i = 5; i < 15; i++) w[i] = 0ULL;
    w[15] = 256ULL;
    for (int i = 16; i < 80; i++) {
        uint64_t s0 = rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
        uint64_t s1 = rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint64_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint64_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 80; i++) {
        uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        uint64_t ch = (e & f) ^ ((~e) & g);
        uint64_t t1 = h + S1 + ch + K512[i] + w[i];
        uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint64_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) out[i * 8 + j] = (uint8_t)(st[i] >> (56 - j * 8));
    }
}

/* ---- TweetNaCl Ed25519 public key derivation (public domain) ---- */
typedef int64_t gf[16];
static const gf gf0 = {0};
static const gf gf1 = {1};
static const gf D2 = {
    0xf159,0x26b2,0x9b94,0xebd6,0xb156,0x8283,0x149a,0x00e0,
    0xd130,0xeef3,0x80f2,0x198e,0xfce7,0x56df,0xd9dc,0x2406
};
static const gf X = {
    0xd51a,0x8f25,0x2d60,0xc956,0xa7b2,0x9525,0xc760,0x692c,
    0xdc5c,0xfdd6,0xe231,0xc0a4,0x53fe,0xcd6e,0x36d3,0x2169
};
static const gf Y = {
    0x6658,0x6666,0x6666,0x6666,0x6666,0x6666,0x6666,0x6666,
    0x6666,0x6666,0x6666,0x6666,0x6666,0x6666,0x6666,0x6666
};

static void set25519(gf r, const gf a) { for (int i = 0; i < 16; i++) r[i] = a[i]; }
static void car25519(gf o) {
    for (int i = 0; i < 16; i++) {
        o[i] += (1LL << 16);
        int64_t c = o[i] >> 16;
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
        o[i] -= c << 16;
    }
}
static void sel25519(gf p, gf q, int b) {
    int64_t c = ~(b - 1);
    for (int i = 0; i < 16; i++) {
        int64_t t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}
static void A(gf o, const gf a, const gf b) { for (int i = 0; i < 16; i++) o[i] = a[i] + b[i]; }
static void Z(gf o, const gf a, const gf b) { for (int i = 0; i < 16; i++) o[i] = a[i] - b[i]; }
static void M(gf o, const gf a, const gf b) {
    int64_t t[31];
    for (int i = 0; i < 31; i++) t[i] = 0;
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++)
            t[i + j] += a[i] * b[j];
    for (int i = 0; i < 15; i++) t[i] += 38 * t[i + 16];
    for (int i = 0; i < 16; i++) o[i] = t[i];
    car25519(o);
    car25519(o);
}
static void S(gf o, const gf a) { M(o, a, a); }
static void inv25519(gf o, const gf i) {
    gf c;
    set25519(c, i);
    for (int a = 253; a >= 0; a--) {
        S(c, c);
        if (a != 2 && a != 4) M(c, c, i);
    }
    set25519(o, c);
}
static void pack25519(uint8_t *o, const gf n) {
    int b;
    gf m, t;
    set25519(t, n);
    car25519(t); car25519(t); car25519(t);
    for (int j = 0; j < 2; j++) {
        m[0] = t[0] - 0xffed;
        for (int i = 1; i < 15; i++) {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        b = (int)((m[15] >> 16) & 1);
        m[14] &= 0xffff;
        sel25519(t, m, 1 - b);
    }
    for (int i = 0; i < 16; i++) {
        o[2 * i] = (uint8_t)(t[i] & 0xff);
        o[2 * i + 1] = (uint8_t)(t[i] >> 8);
    }
}
static void add_pt(gf p[4], gf q[4]) {
    gf a, b, c, d, e, f, g, h, t;
    Z(a, p[1], p[0]);
    Z(t, q[1], q[0]);
    M(a, a, t);
    A(b, p[0], p[1]);
    A(t, q[0], q[1]);
    M(b, b, t);
    M(c, p[3], q[3]);
    M(c, c, D2);
    M(d, p[2], q[2]);
    A(d, d, d);
    Z(e, b, a);
    Z(f, d, c);
    A(g, d, c);
    A(h, b, a);
    M(p[0], e, f);
    M(p[1], h, g);
    M(p[2], g, f);
    M(p[3], e, h);
}
static void cswap_pt(gf p[4], gf q[4], uint8_t b) {
    for (int i = 0; i < 4; i++) sel25519(p[i], q[i], b);
}
static void scalarmult_base(gf p[4], const uint8_t *s) {
    gf q[4];
    set25519(q[0], X);
    set25519(q[1], Y);
    set25519(q[2], gf1);
    M(q[3], X, Y);
    set25519(p[0], gf0);
    set25519(p[1], gf1);
    set25519(p[2], gf1);
    set25519(p[3], gf0);
    for (int i = 255; i >= 0; i--) {
        uint8_t b = (s[i / 8] >> (i & 7)) & 1;
        cswap_pt(p, q, b);
        add_pt(q, p);
        add_pt(p, p);
        cswap_pt(p, q, b);
    }
}
static void ed25519_pk_from_seed(uint8_t pk[32], const uint8_t seed[32]) {
#ifdef USE_LIBSODIUM
    uint8_t sk[64];
    crypto_sign_ed25519_seed_keypair(pk, sk, seed);
#else
    uint8_t d[64];
    sha512_32(seed, d);
    d[0] &= 248;
    d[31] &= 127;
    d[31] |= 64;
    gf p[4], tx, ty, zi;
    scalarmult_base(p, d);
    inv25519(zi, p[2]);
    M(tx, p[0], zi);
    M(ty, p[1], zi);
    pack25519(pk, ty);
    uint8_t xb[32];
    pack25519(xb, tx);
    pk[31] ^= (uint8_t)((xb[0] & 1) << 7);
#endif
}

/* ---- TON Vanity Check ---- */
static const char B64URL[64] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

static uint16_t crc16_ccitt(const uint8_t *data, int len) {
    uint16_t crc = 0;
    for (int i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) : (crc << 1);
        }
    }
    return crc;
}

static void encode_b64url_36(const uint8_t raw[36], char out[48]) {
    for (int i = 0, j = 0; i < 36; i += 3, j += 4) {
        uint32_t v = ((uint32_t)raw[i] << 16) | ((uint32_t)raw[i + 1] << 8) | raw[i + 2];
        out[j]     = B64URL[(v >> 18) & 63];
        out[j + 1] = B64URL[(v >> 12) & 63];
        out[j + 2] = B64URL[(v >> 6)  & 63];
        out[j + 3] = B64URL[v & 63];
    }
}

static const uint8_t TG_CODE_HASH[32] = {
    0x91,0x49,0xae,0x51,0xc1,0xe4,0x68,0x97,0x10,0xce,0xbf,0x78,0x30,0x29,0x7b,0x16,
    0xac,0xfb,0xad,0xb3,0x63,0xa9,0x20,0xa5,0x37,0x89,0x3e,0x7f,0xfe,0xec,0xa7,0x68
};

static int matches_suffix(const char addr[48], const char *suffix, int slen, int case_sensitive) {
    int off = 48 - slen;
    for (int i = 0; i < slen; i++) {
        char a = addr[off + i];
        char b = suffix[i];
        if (!case_sensitive) {
            if (a >= 'A' && a <= 'Z') a += 32;
            if (b >= 'A' && b <= 'Z') b += 32;
        }
        if (a != b) return 0;
    }
    return 1;
}

static int matches_pattern(const char addr[48], const int *pat_pos, const char *pat_chars, int pat_len, int case_sensitive) {
    for (int i = 0; i < pat_len; i++) {
        int pos = pat_pos[i];
        if (pos < 0 || pos >= 48) return 0;
        char a = addr[pos];
        char b = pat_chars[i];
        if (!case_sensitive) {
            if (a >= 'A' && a <= 'Z') a += 32;
            if (b >= 'A' && b <= 'Z') b += 32;
        }
        if (a != b) return 0;
    }
    return 1;
}

typedef struct {
    int idx;
    int ver;
    int bounce;
} VanityHit;

typedef struct {
    const uint8_t *seeds;
    int start;
    int end;
    const char *suffix;
    int slen;
    const int *pat_pos;
    const char *pat_chars;
    int pat_len;
    int flags;
    const uint8_t *w5_code_hash;
    uint16_t w5_code_depth;
    const uint8_t *w4_code_hash;
    uint16_t w4_code_depth;
    VanityHit *hits;
    int max_hits;
#ifdef _WIN32
    volatile LONG *hit_count;
#else
    volatile int *hit_count;
#endif
} WorkerArgs;

static inline int atomic_inc_hit(WorkerArgs *wa) {
#ifdef _WIN32
    return (int)(InterlockedIncrement(wa->hit_count) - 1);
#else
    return __atomic_fetch_add(wa->hit_count, 1, __ATOMIC_RELAXED);
#endif
}

static inline int atomic_load_hit(const WorkerArgs *wa) {
#ifdef _WIN32
    return (int)InterlockedCompareExchange((volatile LONG *)wa->hit_count, 0, 0);
#else
    return __atomic_load_n(wa->hit_count, __ATOMIC_RELAXED);
#endif
}

static void check_addr(const uint8_t account_id[32], int ver, WorkerArgs *wa, int idx) {
    int is_testnet = (wa->flags & 64) ? 0x80 : 0x00;
    for (int b = 0; b < 2; b++) {
        if (b == 0 && !(wa->flags & 4)) continue;
        if (b == 1 && !(wa->flags & 8)) continue;
        uint8_t raw[36];
        raw[0] = (uint8_t)((b ? 0x11 : 0x51) | is_testnet);
        raw[1] = 0x00;
        memcpy(raw + 2, account_id, 32);
        uint16_t crc = crc16_ccitt(raw, 34);
        raw[34] = (uint8_t)(crc >> 8);
        raw[35] = (uint8_t)(crc & 0xff);
        char b64[48];
        encode_b64url_36(raw, b64);
        int ok = wa->pat_pos
            ? matches_pattern(b64, wa->pat_pos, wa->pat_chars, wa->pat_len, wa->flags & 16)
            : matches_suffix(b64, wa->suffix, wa->slen, wa->flags & 16);
        if (ok) {
            int slot = atomic_inc_hit(wa);
            if (slot < wa->max_hits) {
                wa->hits[slot].idx = idx;
                wa->hits[slot].ver = ver;
                wa->hits[slot].bounce = b;
            }
        }
    }
}

static void run_worker(WorkerArgs *wa) {
    for (int idx = wa->start; idx < wa->end; idx++) {
        if (atomic_load_hit(wa) >= wa->max_hits) break;
        uint8_t pk[32];
        ed25519_pk_from_seed(pk, wa->seeds + (size_t)idx * 32);

        if (wa->flags & 1) {
            uint8_t buf[43] = {0x00, 0x51, 0x80, 0x00, 0x00, 0x00, 0x3f, 0xff, 0xff, 0x88};
            buf[10] = 0x80 | (pk[0] >> 1);
            for (int i = 1; i < 32; i++) buf[10 + i] = ((pk[i - 1] & 1) << 7) | (pk[i] >> 1);
            buf[42] = ((pk[31] & 1) << 7) | 0x20;
            uint8_t dhash[32], acc[32];
            sha256_mem(buf, 43, dhash);
            uint8_t si[71];
            si[0] = 0x02; si[1] = 0x01; si[2] = 0x34;
            si[3] = (uint8_t)(wa->w5_code_depth >> 8); si[4] = (uint8_t)(wa->w5_code_depth & 0xff);
            si[5] = 0; si[6] = 0;
            memcpy(si + 7, wa->w5_code_hash, 32);
            memcpy(si + 39, dhash, 32);
            sha256_mem(si, 71, acc);
            check_addr(acc, 5, wa, idx);
        }

        if (wa->flags & 2) {
            uint8_t buf[43] = {0x00, 0x51, 0x00, 0x00, 0x00, 0x00, 0x29, 0xa9, 0xa3, 0x17};
            memcpy(buf + 10, pk, 32);
            buf[42] = 0x40;
            uint8_t dhash[32], acc[32];
            sha256_mem(buf, 43, dhash);
            uint8_t si[71];
            si[0] = 0x02; si[1] = 0x01; si[2] = 0x34;
            si[3] = (uint8_t)(wa->w4_code_depth >> 8); si[4] = (uint8_t)(wa->w4_code_depth & 0xff);
            si[5] = 0; si[6] = 0;
            memcpy(si + 7, wa->w4_code_hash, 32);
            memcpy(si + 39, dhash, 32);
            sha256_mem(si, 71, acc);
            check_addr(acc, 4, wa, idx);
        }

        if (wa->flags & 32) {
            /* WalletTg: 41-byte storage { 0x00:uint8, seqno=0:uint32, subwalletId:uint32, pubkey:256 } */
            uint8_t buf[43] = {0x00, 0x52, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7f, 0xff, 0x7f, 0x11};
            if (wa->flags & 64) buf[10] = 0xfd; /* testnet subwalletId 0x7fff7ffd */
            memcpy(buf + 11, pk, 32);
            uint8_t dhash[32], acc[32];
            sha256_mem(buf, 43, dhash);
            uint8_t si[71];
            si[0] = 0x02; si[1] = 0x01; si[2] = 0x34;
            si[3] = 0; si[4] = 0; si[5] = 0; si[6] = 0; /* depth 0 for both refs */
            memcpy(si + 7, TG_CODE_HASH, 32);
            memcpy(si + 39, dhash, 32);
            sha256_mem(si, 71, acc);
            check_addr(acc, 6, wa, idx);
        }
    }
}

#ifdef _WIN32
static DWORD WINAPI worker_fn(LPVOID arg) { run_worker((WorkerArgs *)arg); return 0; }
#else
static void *worker_fn(void *arg) { run_worker((WorkerArgs *)arg); return NULL; }
#endif

static int run_workers_mt(
    const uint8_t *seeds, int count,
    const char *suffix, int slen,
    const int *pat_pos, const char *pat_chars, int pat_len,
    int flags,
    const uint8_t *w5_code_hash, uint16_t w5_code_depth,
    const uint8_t *w4_code_hash, uint16_t w4_code_depth,
    int nthreads, VanityHit *out_hits, int max_hits
) {
    if (!seeds || !w5_code_hash || !w4_code_hash || !out_hits) return -3;
    if (pat_pos) {
        if (!pat_chars || pat_len <= 0 || pat_len > 48) return -3;
    } else {
        if (!suffix || slen <= 0 || slen > 48) return -3;
    }
    if (count < 0 || max_hits <= 0) return -3;
    if (count == 0) return 0;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;
    if (nthreads > count) nthreads = count;

#ifdef _WIN32
    volatile LONG hit_count = 0;
    HANDLE th[32];
#else
    volatile int hit_count = 0;
    pthread_t th[32];
#endif
    WorkerArgs args[32];

    int chunk = (count + nthreads - 1) / nthreads;
    int created = 0;
    int err = 0;
    for (int t = 0; t < nthreads; t++) {
        int s = t * chunk;
        int e = s + chunk;
        if (e > count) e = count;
        if (s >= e) break;
        args[created] = (WorkerArgs){
            seeds, s, e, suffix, slen, pat_pos, pat_chars, pat_len, flags,
            w5_code_hash, w5_code_depth, w4_code_hash, w4_code_depth,
            out_hits, max_hits, &hit_count
        };
#ifdef _WIN32
        th[created] = CreateThread(NULL, 0, worker_fn, &args[created], 0, NULL);
        if (th[created] == NULL) { err = -4; break; }
#else
        if (pthread_create(&th[created], NULL, worker_fn, &args[created]) != 0) {
            err = -4;
            break;
        }
#endif
        created++;
    }

#ifdef _WIN32
    if (created > 0) WaitForMultipleObjects((DWORD)created, th, TRUE, INFINITE);
    for (int t = 0; t < created; t++) CloseHandle(th[t]);
#else
    for (int t = 0; t < created; t++) pthread_join(th[t], NULL);
#endif
    if (err != 0) return err;
    int total = (int)hit_count;
    return total > max_hits ? max_hits : total;
}

EXPORT int check_batch_mt(
    const uint8_t *seeds, int count,
    const char *suffix, int slen, int flags,
    const uint8_t *w5_code_hash, uint16_t w5_code_depth,
    const uint8_t *w4_code_hash, uint16_t w4_code_depth,
    int nthreads, VanityHit *out_hits, int max_hits
) {
    return run_workers_mt(
        seeds, count, suffix, slen, NULL, NULL, 0, flags,
        w5_code_hash, w5_code_depth, w4_code_hash, w4_code_depth,
        nthreads, out_hits, max_hits
    );
}

EXPORT int check_pattern_mt(
    const uint8_t *seeds, int count,
    const int *pat_pos, const char *pat_chars, int pat_len, int flags,
    const uint8_t *w5_code_hash, uint16_t w5_code_depth,
    const uint8_t *w4_code_hash, uint16_t w4_code_depth,
    int nthreads, VanityHit *out_hits, int max_hits
) {
    return run_workers_mt(
        seeds, count, NULL, 0, pat_pos, pat_chars, pat_len, flags,
        w5_code_hash, w5_code_depth, w4_code_hash, w4_code_depth,
        nthreads, out_hits, max_hits
    );
}
