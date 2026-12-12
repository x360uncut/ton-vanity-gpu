// OpenCL C kernel for TON Vanity Wallet Generator (NVIDIA, AMD, Intel)

__constant ulong K512[80] = {
    0x428a2f98d728ae22UL, 0x7137449123ef65cdUL, 0xb5c0fbcfec4d3b2fUL, 0xe9b5dba58189dbbcUL,
    0x3956c25bf348b538UL, 0x59f111f1b605d019UL, 0x923f82a4af194f9bUL, 0xab1c5ed5da6d8118UL,
    0xd807aa98a3030242UL, 0x12835b0145706fbeUL, 0x243185be4ee4b28cUL, 0x550c7dc3d5ffb4e2UL,
    0x72be5d74f27b896fUL, 0x80deb1fe3b1696b1UL, 0x9bdc06a725c71235UL, 0xc19bf174cf692694UL,
    0xe49b69c19ef14ad2UL, 0xefbe4786384f25e3UL, 0x0fc19dc68b8cd5b5UL, 0x240ca1cc77ac9c65UL,
    0x2de92c6f592b0275UL, 0x4a7484aa6ea6e483UL, 0x5cb0a9dcbd41fbd4UL, 0x76f988da831153b5UL,
    0x983e5152ee66dfabUL, 0xa831c66d2db43210UL, 0xb00327c898fb213fUL, 0xbf597fc7beef0ee4UL,
    0xc6e00bf33da88fc2UL, 0xd5a79147930aa725UL, 0x06ca6351e003826fUL, 0x142929670a0e6e70UL,
    0x27b70a8546d22ffcUL, 0x2e1b21385c26c926UL, 0x4d2c6dfc5ac42aedUL, 0x53380d139d95b3dfUL,
    0x650a73548baf63deUL, 0x766a0abb3c77b2a8UL, 0x81c2c92e47edaee6UL, 0x92722c851482353bUL,
    0xa2bfe8a14cf10364UL, 0xa81a664bbc423001UL, 0xc24b8b70d0f89791UL, 0xc76c51a30654be30UL,
    0xd192e819d6ef5218UL, 0xd69906245565a910UL, 0xf40e35855771202aUL, 0x106aa07032bbd1b8UL,
    0x19a4c116b8d2d0c8UL, 0x1e376c085141ab53UL, 0x2748774cdf8eeb99UL, 0x34b0bcb5e19b48a8UL,
    0x391c0cb3c5c95a63UL, 0x4ed8aa4ae3418acbUL, 0x5b9cca4f7763e373UL, 0x682e6ff3d6b2b8a3UL,
    0x748f82ee5defb2fcUL, 0x78a5636f43172f60UL, 0x84c87814a1f0ab72UL, 0x8cc702081a6439ecUL,
    0x90befffa23631e28UL, 0xa4506cebde82bde9UL, 0xbef9a3f7b2c67915UL, 0xc67178f2e372532bUL,
    0xca273eceea26619cUL, 0xd186b8c721c0c207UL, 0xeada7dd6cde0eb1eUL, 0xf57d4f7fee6ed178UL,
    0x06f067aa72176fbaUL, 0x0a637dc5a2c898a6UL, 0x113f9804bef90daeUL, 0x1b710b35131c471bUL,
    0x28db77f523047d84UL, 0x32caab7b40c72493UL, 0x3c9ebe0a15c9bebcUL, 0x431d67c49c100d4cUL,
    0x4cc5d4becb3e42b6UL, 0x597f299cfc657e2aUL, 0x5fcb6fab3ad6faecUL, 0x6c44198c4a475817UL
};

__constant ulong H512_INIT[8] = {
    0x6a09e667f3bcc908UL, 0xbb67ae8584caa73bUL, 0x3c6ef372fe94f82bUL, 0xa54ff53a5f1d36f1UL,
    0x510e527fade682d1UL, 0x9b05688c2b3e6c1fUL, 0x1f83d9abfb41bd6bUL, 0x5be0cd19137e2179UL
};

__constant uint K256[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

inline ulong rotr64(ulong x, int n) {
    return (x >> n) | (x << (64 - n));
}

inline uint rotr32(uint x, int n) {
    return (x >> n) | (x << (32 - n));
}

inline uint rotl32(uint x, int n) {
    return (x << n) | (x >> (32 - n));
}

inline ulong load_be64(const uchar* p) {
    return ((ulong)p[0] << 56) | ((ulong)p[1] << 48) |
           ((ulong)p[2] << 40) | ((ulong)p[3] << 32) |
           ((ulong)p[4] << 24) | ((ulong)p[5] << 16) |
           ((ulong)p[6] << 8)  | (ulong)p[7];
}

inline void store_be64_priv(uchar* p, ulong v) {
    p[0] = (uchar)(v >> 56); p[1] = (uchar)(v >> 48);
    p[2] = (uchar)(v >> 40); p[3] = (uchar)(v >> 32);
    p[4] = (uchar)(v >> 24); p[5] = (uchar)(v >> 16);
    p[6] = (uchar)(v >> 8);  p[7] = (uchar)(v);
}

inline void store_be64_glob(__global uchar* p, ulong v) {
    p[0] = (uchar)(v >> 56); p[1] = (uchar)(v >> 48);
    p[2] = (uchar)(v >> 40); p[3] = (uchar)(v >> 32);
    p[4] = (uchar)(v >> 24); p[5] = (uchar)(v >> 16);
    p[6] = (uchar)(v >> 8);  p[7] = (uchar)(v);
}

void sha512_transform(ulong state[8], const ulong block_be[16]) {
    ulong w[16];
    for (int i = 0; i < 16; i++) w[i] = block_be[i];

    ulong a = state[0], b = state[1], c = state[2], d = state[3];
    ulong e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 80; i++) {
        ulong wi;
        if (i < 16) {
            wi = w[i];
        } else {
            ulong w15 = w[(i - 15) & 15];
            ulong w2  = w[(i - 2) & 15];
            ulong s0 = rotr64(w15, 1) ^ rotr64(w15, 8) ^ (w15 >> 7);
            ulong s1 = rotr64(w2, 19) ^ rotr64(w2, 61) ^ (w2 >> 6);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        ulong S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        ulong ch = (e & f) ^ ((~e) & g);
        ulong temp1 = h + S1 + ch + K512[i] + wi;
        ulong S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        ulong maj = (a & b) ^ (a & c) ^ (b & c);
        ulong temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void sha512_bytes(const uchar* msg, int len, ulong out_state[8]) {
    for (int i = 0; i < 8; i++) out_state[i] = H512_INIT[i];

    uchar buf[128];
    int pos = 0;
    while (pos + 128 <= len) {
        ulong blk[16];
        for (int i = 0; i < 16; i++) blk[i] = load_be64(msg + pos + i * 8);
        sha512_transform(out_state, blk);
        pos += 128;
    }

    int rem = len - pos;
    for (int i = 0; i < 128; i++) buf[i] = 0;
    for (int i = 0; i < rem; i++) buf[i] = msg[pos + i];
    buf[rem] = 0x80;

    if (rem >= 112) {
        ulong blk[16];
        for (int i = 0; i < 16; i++) blk[i] = load_be64(buf + i * 8);
        sha512_transform(out_state, blk);
        for (int i = 0; i < 128; i++) buf[i] = 0;
    }

    ulong blk[16];
    for (int i = 0; i < 14; i++) blk[i] = load_be64(buf + i * 8);
    blk[14] = 0UL;
    blk[15] = (ulong)len * 8UL;
    sha512_transform(out_state, blk);
}

void hmac_sha512_empty_msg(const uchar* key, int key_len, ulong out_entropy_words[8]) {
    uchar k_pad[128];
    for (int i = 0; i < 128; i++) k_pad[i] = 0;

    if (key_len > 128) {
        ulong ks[8];
        sha512_bytes(key, key_len, ks);
        for (int i = 0; i < 8; i++) store_be64_priv(k_pad + i * 8, ks[i]);
    } else {
        for (int i = 0; i < key_len; i++) k_pad[i] = key[i];
    }

    ulong inner_state[8];
    for (int i = 0; i < 8; i++) inner_state[i] = H512_INIT[i];

    ulong blk[16];
    for (int i = 0; i < 16; i++) blk[i] = load_be64(k_pad + i * 8) ^ 0x3636363636363636UL;
    sha512_transform(inner_state, blk);

    blk[0] = 0x8000000000000000UL;
    for (int i = 1; i < 15; i++) blk[i] = 0UL;
    blk[15] = 128UL * 8UL;
    sha512_transform(inner_state, blk);

    ulong outer_state[8];
    for (int i = 0; i < 8; i++) outer_state[i] = H512_INIT[i];
    for (int i = 0; i < 16; i++) blk[i] = load_be64(k_pad + i * 8) ^ 0x5c5c5c5c5c5c5c5cUL;
    sha512_transform(outer_state, blk);

    for (int i = 0; i < 8; i++) blk[i] = inner_state[i];
    blk[8] = 0x8000000000000000UL;
    for (int i = 9; i < 15; i++) blk[i] = 0UL;
    blk[15] = 192UL * 8UL;
    sha512_transform(outer_state, blk);

    for (int i = 0; i < 8; i++) out_entropy_words[i] = outer_state[i];
}

void hmac_midstate_64(const ulong key_words[8], ulong ipad_state[8], ulong opad_state[8]) {
    ulong blk[16];
    for (int i = 0; i < 8; i++) ipad_state[i] = H512_INIT[i];
    for (int i = 0; i < 8; i++) blk[i] = key_words[i] ^ 0x3636363636363636UL;
    for (int i = 8; i < 16; i++) blk[i] = 0x3636363636363636UL;
    sha512_transform(ipad_state, blk);

    for (int i = 0; i < 8; i++) opad_state[i] = H512_INIT[i];
    for (int i = 0; i < 8; i++) blk[i] = key_words[i] ^ 0x5c5c5c5c5c5c5c5cUL;
    for (int i = 8; i < 16; i++) blk[i] = 0x5c5c5c5c5c5c5c5cUL;
    sha512_transform(opad_state, blk);
}

inline void hmac_round_64(
    const ulong ipad_state[8],
    const ulong opad_state[8],
    const ulong msg_words[8],
    ulong out_words[8]
) {
    ulong st[8];
    ulong blk[16];

    for (int i = 0; i < 8; i++) st[i] = ipad_state[i];
    for (int i = 0; i < 8; i++) blk[i] = msg_words[i];
    blk[8] = 0x8000000000000000UL;
    for (int i = 9; i < 15; i++) blk[i] = 0UL;
    blk[15] = 192UL * 8UL;
    sha512_transform(st, blk);

    for (int i = 0; i < 8; i++) blk[i] = st[i];
    blk[8] = 0x8000000000000000UL;
    for (int i = 9; i < 15; i++) blk[i] = 0UL;
    blk[15] = 192UL * 8UL;

    for (int i = 0; i < 8; i++) st[i] = opad_state[i];
    sha512_transform(st, blk);

    for (int i = 0; i < 8; i++) out_words[i] = st[i];
}

void hmac_salt_20(
    const ulong ipad_state[8],
    const ulong opad_state[8],
    const ulong salt_w0,
    const ulong salt_w1,
    const ulong salt_w2,
    ulong out_words[8]
) {
    ulong st[8];
    ulong blk[16];

    for (int i = 0; i < 8; i++) st[i] = ipad_state[i];
    blk[0] = salt_w0;
    blk[1] = salt_w1;
    blk[2] = salt_w2;
    for (int i = 3; i < 15; i++) blk[i] = 0UL;
    blk[15] = (128UL + 20UL) * 8UL;
    sha512_transform(st, blk);

    for (int i = 0; i < 8; i++) blk[i] = st[i];
    blk[8] = 0x8000000000000000UL;
    for (int i = 9; i < 15; i++) blk[i] = 0UL;
    blk[15] = 192UL * 8UL;

    for (int i = 0; i < 8; i++) st[i] = opad_state[i];
    sha512_transform(st, blk);

    for (int i = 0; i < 8; i++) out_words[i] = st[i];
}

#define CHACHA_QR(a, b, c, d) \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);

void chacha12_block(ulong k0, ulong k1, ulong k2, ulong k3, ulong tid, ulong out[8]) {
    uint s[16] = {
        0x61707865U, 0x3320646eU, 0x79622d32U, 0x6b206574U,
        (uint)(k0 & 0xffffffffU), (uint)(k0 >> 32),
        (uint)(k1 & 0xffffffffU), (uint)(k1 >> 32),
        (uint)(k2 & 0xffffffffU), (uint)(k2 >> 32),
        (uint)(k3 & 0xffffffffU), (uint)(k3 >> 32),
        (uint)(tid & 0xffffffffU), (uint)(tid >> 32),
        0U, 0U
    };
    uint x[16];
    for (int i = 0; i < 16; i++) x[i] = s[i];

    for (int i = 0; i < 6; i++) {
        CHACHA_QR(x[0], x[4], x[8],  x[12]);
        CHACHA_QR(x[1], x[5], x[9],  x[13]);
        CHACHA_QR(x[2], x[6], x[10], x[14]);
        CHACHA_QR(x[3], x[7], x[11], x[15]);
        CHACHA_QR(x[0], x[5], x[10], x[15]);
        CHACHA_QR(x[1], x[6], x[11], x[12]);
        CHACHA_QR(x[2], x[7], x[8],  x[13]);
        CHACHA_QR(x[3], x[4], x[9],  x[14]);
    }

    for (int i = 0; i < 8; i++) {
        uint lo = x[2 * i] + s[2 * i];
        uint hi = x[2 * i + 1] + s[2 * i + 1];
        out[i] = ((ulong)hi << 32) | (ulong)lo;
    }
}

#undef CHACHA_QR

typedef struct {
    ushort indices[24];
    ulong entropy[8];
} ValidCandidate;

__kernel void find_valid_phrases(
    ulong k0, ulong k1, ulong k2, ulong k3,
    int total_phrases,
    int max_valid,
    __global ValidCandidate* out_valid,
    __global volatile int* out_count,
    __global const char* WORDS,
    __global const uchar* WORD_LENS
) {
    int tid = (int)get_global_id(0);
    if (tid >= total_phrases) return;

    ulong rnd[8];
    chacha12_block(k0, k1, k2, k3, (ulong)tid, rnd);

    ushort idx[24];
    uchar phrase[224];
    int pos = 0;

    for (int i = 0; i < 24; i++) {
        int bit_pos = i * 11;
        int w_idx = bit_pos >> 6;
        int shift = bit_pos & 63;
        ulong val = rnd[w_idx] >> shift;
        if (shift > 53) {
            val |= rnd[w_idx + 1] << (64 - shift);
        }
        ushort w = (ushort)(val & 2047UL);
        idx[i] = w;
        uchar wlen = WORD_LENS[w];
        for (int j = 0; j < wlen; j++) {
            phrase[pos++] = (uchar)WORDS[w * 8 + j];
        }
        if (i < 23) phrase[pos++] = (uchar)' ';
    }

    ulong entropy[8];
    hmac_sha512_empty_msg(phrase, pos, entropy);

    ulong ipad[8], opad[8];
    hmac_midstate_64(entropy, ipad, opad);

    ulong u[8], acc[8];
    hmac_salt_20(ipad, opad, 0x544f4e2073656564UL, 0x2076657273696f6eUL, 0x0000000180000000UL, u);
    for (int i = 0; i < 8; i++) acc[i] = u[i];

    for (int iter = 1; iter < 390; iter++) {
        hmac_round_64(ipad, opad, u, u);
        for (int i = 0; i < 8; i++) acc[i] ^= u[i];
    }

    if ((acc[0] >> 56) == 0UL) {
        int slot = atomic_inc(out_count);
        if (slot < max_valid) {
            for (int i = 0; i < 24; i++) out_valid[slot].indices[i] = idx[i];
            for (int i = 0; i < 8; i++) out_valid[slot].entropy[i] = entropy[i];
        }
    }
}

__kernel void derive_seeds(
    __global const ValidCandidate* valid,
    int valid_count,
    __global uchar* out_seeds
) {
    int tid = (int)get_global_id(0);
    if (tid >= valid_count) return;

    ulong entropy[8];
    for (int i = 0; i < 8; i++) entropy[i] = valid[tid].entropy[i];

    ulong ipad[8], opad[8];
    hmac_midstate_64(entropy, ipad, opad);

    ulong u[8], acc[8];
    hmac_salt_20(ipad, opad, 0x544f4e2064656661UL, 0x756c742073656564UL, 0x0000000180000000UL, u);
    for (int i = 0; i < 8; i++) acc[i] = u[i];

    for (int iter = 1; iter < 100000; iter++) {
        hmac_round_64(ipad, opad, u, u);
        for (int i = 0; i < 8; i++) acc[i] ^= u[i];
    }

    __global uchar* dst = out_seeds + tid * 32;
    for (int i = 0; i < 4; i++) store_be64_glob(dst + i * 8, acc[i]);
}

uchar sha256_first_byte_16(ulong e0_be, ulong e1_be) {
    uint w[16];
    w[0] = (uint)(e0_be >> 32);
    w[1] = (uint)(e0_be & 0xffffffffU);
    w[2] = (uint)(e1_be >> 32);
    w[3] = (uint)(e1_be & 0xffffffffU);
    w[4] = 0x80000000U;
    for (int i = 5; i < 15; i++) w[i] = 0U;
    w[15] = 128U;

    uint a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;

    for (int i = 0; i < 64; i++) {
        uint wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint w15 = w[(i - 15) & 15];
            uint w2  = w[(i - 2) & 15];
            uint s0 = rotr32(w15, 7) ^ rotr32(w15, 18) ^ (w15 >> 3);
            uint s1 = rotr32(w2, 17) ^ rotr32(w2, 19) ^ (w2 >> 10);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint ch = (e & f) ^ ((~e) & g);
        uint t1 = h + S1 + ch + K256[i] + wi;
        uint S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint maj = (a & b) ^ (a & c) ^ (b & c);
        uint t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    return (uchar)((0x6a09e667U + a) >> 24);
}

void hmac_sha512_short(
    const uchar* key, int key_len,
    const uchar* msg, int msg_len,
    ulong out_words[8]
) {
    uchar k_pad[128];
    for (int i = 0; i < 128; i++) k_pad[i] = 0;
    for (int i = 0; i < key_len; i++) k_pad[i] = key[i];

    ulong ipad[8], opad[8], blk[16];
    for (int i = 0; i < 8; i++) { ipad[i] = H512_INIT[i]; opad[i] = H512_INIT[i]; }

    for (int i = 0; i < 16; i++) blk[i] = load_be64(k_pad + i * 8) ^ 0x3636363636363636UL;
    sha512_transform(ipad, blk);

    for (int i = 0; i < 16; i++) blk[i] = load_be64(k_pad + i * 8) ^ 0x5c5c5c5c5c5c5c5cUL;
    sha512_transform(opad, blk);

    uchar mbuf[128];
    for (int i = 0; i < 128; i++) mbuf[i] = 0;
    for (int i = 0; i < msg_len; i++) mbuf[i] = msg[i];
    mbuf[msg_len] = 0x80;

    for (int i = 0; i < 14; i++) blk[i] = load_be64(mbuf + i * 8);
    blk[14] = 0UL;
    blk[15] = (ulong)(128 + msg_len) * 8UL;
    sha512_transform(ipad, blk);

    for (int i = 0; i < 8; i++) blk[i] = ipad[i];
    blk[8] = 0x8000000000000000UL;
    for (int i = 9; i < 15; i++) blk[i] = 0UL;
    blk[15] = 192UL * 8UL;
    sha512_transform(opad, blk);

    for (int i = 0; i < 8; i++) out_words[i] = opad[i];
}

__kernel void bip39_12_derive(
    ulong k0, ulong k1, ulong k2, ulong k3,
    int total_count,
    __global ushort* out_indices,
    __global uchar* out_keys,
    __global const char* WORDS,
    __global const uchar* WORD_LENS
) {
    int tid = (int)get_global_id(0);
    if (tid >= total_count) return;

    ulong rnd[8];
    chacha12_block(k0, k1, k2, k3, (ulong)tid, rnd);
    ulong e0 = rnd[0];
    ulong e1 = rnd[1];
    uchar csum4 = sha256_first_byte_16(e0, e1) >> 4;

    ushort idx[12];
    idx[0]  = (ushort)((e0 >> 53) & 2047UL);
    idx[1]  = (ushort)((e0 >> 42) & 2047UL);
    idx[2]  = (ushort)((e0 >> 31) & 2047UL);
    idx[3]  = (ushort)((e0 >> 20) & 2047UL);
    idx[4]  = (ushort)((e0 >> 9)  & 2047UL);
    idx[5]  = (ushort)(((e0 & 511UL) << 2) | (e1 >> 62));
    idx[6]  = (ushort)((e1 >> 51) & 2047UL);
    idx[7]  = (ushort)((e1 >> 40) & 2047UL);
    idx[8]  = (ushort)((e1 >> 29) & 2047UL);
    idx[9]  = (ushort)((e1 >> 18) & 2047UL);
    idx[10] = (ushort)((e1 >> 7)  & 2047UL);
    idx[11] = (ushort)(((e1 & 127UL) << 4) | csum4);

    uchar phrase[128];
    for (int i = 0; i < 128; i++) phrase[i] = 0;
    int pos = 0;
    for (int i = 0; i < 12; i++) {
        ushort w = idx[i];
        out_indices[tid * 12 + i] = w;
        uchar wlen = WORD_LENS[w];
        for (int j = 0; j < wlen; j++) phrase[pos++] = (uchar)WORDS[w * 8 + j];
        if (i < 11) phrase[pos++] = (uchar)' ';
    }

    ulong ipad[8], opad[8], blk[16];
    for (int i = 0; i < 8; i++) { ipad[i] = H512_INIT[i]; opad[i] = H512_INIT[i]; }
    for (int i = 0; i < 16; i++) blk[i] = load_be64(phrase + i * 8) ^ 0x3636363636363636UL;
    sha512_transform(ipad, blk);
    for (int i = 0; i < 16; i++) blk[i] = load_be64(phrase + i * 8) ^ 0x5c5c5c5c5c5c5c5cUL;
    sha512_transform(opad, blk);

    ulong u[8], acc[8];
    {
        ulong st[8];
        for (int i = 0; i < 8; i++) st[i] = ipad[i];
        blk[0] = 0x6d6e656d6f6e6963UL;
        blk[1] = 0x0000000180000000UL;
        for (int i = 2; i < 15; i++) blk[i] = 0UL;
        blk[15] = (128UL + 12UL) * 8UL;
        sha512_transform(st, blk);

        for (int i = 0; i < 8; i++) blk[i] = st[i];
        blk[8] = 0x8000000000000000UL;
        for (int i = 9; i < 15; i++) blk[i] = 0UL;
        blk[15] = 192UL * 8UL;
        for (int i = 0; i < 8; i++) st[i] = opad[i];
        sha512_transform(st, blk);
        for (int i = 0; i < 8; i++) { u[i] = st[i]; acc[i] = st[i]; }
    }

    for (int iter = 1; iter < 2048; iter++) {
        hmac_round_64(ipad, opad, u, u);
        for (int i = 0; i < 8; i++) acc[i] ^= u[i];
    }

    uchar bip39_seed[64];
    for (int i = 0; i < 8; i++) store_be64_priv(bip39_seed + i * 8, acc[i]);

    const uchar master_key[12] = {'e','d','2','5','5','1','9',' ','s','e','e','d'};
    ulong I[8];
    hmac_sha512_short(master_key, 12, bip39_seed, 64, I);

    uchar key[32], cc[32];
    for (int i = 0; i < 4; i++) {
        store_be64_priv(key + i * 8, I[i]);
        store_be64_priv(cc  + i * 8, I[i + 4]);
    }

    for (int p = 0; p < 3; p++) {
        uchar data[37];
        data[0] = 0;
        for (int i = 0; i < 32; i++) data[1 + i] = key[i];
        uint idx_be = (p == 0) ? 0x8000002cU : ((p == 1) ? 0x8000025fU : 0x80000000U);
        data[33] = (uchar)(idx_be >> 24);
        data[34] = (uchar)(idx_be >> 16);
        data[35] = (uchar)(idx_be >> 8);
        data[36] = (uchar)(idx_be & 0xff);
        hmac_sha512_short(cc, 32, data, 37, I);
        for (int i = 0; i < 4; i++) {
            store_be64_priv(key + i * 8, I[i]);
            store_be64_priv(cc  + i * 8, I[i + 4]);
        }
    }

    __global uchar* dst = out_keys + tid * 32;
    for (int i = 0; i < 32; i++) dst[i] = key[i];
}
