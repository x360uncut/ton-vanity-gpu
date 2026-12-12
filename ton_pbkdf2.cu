typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__constant__ uint64_t K512[80] = {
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

__constant__ uint64_t H512_INIT[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
};

__constant__ char WORDS[2048][8];
__constant__ uint8_t WORD_LENS[2048];

__device__ __forceinline__ uint64_t rotr64(uint64_t x, int n) {
    return (x >> n) | (x << (64 - n));
}

__device__ __forceinline__ uint64_t bswap64(uint64_t x) {
    return ((x & 0xff00000000000000ULL) >> 56) |
           ((x & 0x00ff000000000000ULL) >> 40) |
           ((x & 0x0000ff0000000000ULL) >> 24) |
           ((x & 0x000000ff00000000ULL) >> 8)  |
           ((x & 0x00000000ff000000ULL) << 8)  |
           ((x & 0x0000000000ff0000ULL) << 24) |
           ((x & 0x000000000000ff00ULL) << 40) |
           ((x & 0x00000000000000ffULL) << 56);
}

__device__ void sha512_transform(uint64_t state[8], const uint64_t block_be[16]) {
    uint64_t w[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        w[i] = block_be[i];
    }

    uint64_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint64_t e = state[4], f = state[5], g = state[6], h = state[7];

    #pragma unroll 16
    for (int i = 0; i < 80; i++) {
        uint64_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint64_t w15 = w[(i - 15) & 15];
            uint64_t w2  = w[(i - 2) & 15];
            uint64_t s0 = rotr64(w15, 1) ^ rotr64(w15, 8) ^ (w15 >> 7);
            uint64_t s1 = rotr64(w2, 19) ^ rotr64(w2, 61) ^ (w2 >> 6);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint64_t S1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        uint64_t ch = (e & f) ^ ((~e) & g);
        uint64_t temp1 = h + S1 + ch + K512[i] + wi;
        uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint64_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

__device__ void sha512_bytes(const uint8_t* msg, int len, uint64_t out_state[8]) {
    #pragma unroll
    for (int i = 0; i < 8; i++) out_state[i] = H512_INIT[i];

    uint8_t buf[128];
    int pos = 0;
    while (pos + 128 <= len) {
        uint64_t blk[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            uint64_t v;
            memcpy(&v, msg + pos + i * 8, 8);
            blk[i] = bswap64(v);
        }
        sha512_transform(out_state, blk);
        pos += 128;
    }

    int rem = len - pos;
    #pragma unroll
    for (int i = 0; i < 128; i++) buf[i] = 0;
    for (int i = 0; i < rem; i++) buf[i] = msg[pos + i];
    buf[rem] = 0x80;

    if (rem >= 112) {
        uint64_t blk[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            uint64_t v;
            memcpy(&v, buf + i * 8, 8);
            blk[i] = bswap64(v);
        }
        sha512_transform(out_state, blk);
        #pragma unroll
        for (int i = 0; i < 128; i++) buf[i] = 0;
    }

    uint64_t blk[16];
    #pragma unroll
    for (int i = 0; i < 14; i++) {
        uint64_t v;
        memcpy(&v, buf + i * 8, 8);
        blk[i] = bswap64(v);
    }
    blk[14] = 0ULL;
    blk[15] = (uint64_t)len * 8ULL;
    sha512_transform(out_state, blk);
}

// Compute HMAC-SHA512(key, "") where key can be > 128 bytes (up to 256 bytes)
__device__ void hmac_sha512_empty_msg(const uint8_t* key, int key_len, uint64_t out_entropy_words[8]) {
    uint8_t k_pad[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) k_pad[i] = 0;

    if (key_len > 128) {
        uint64_t ks[8];
        sha512_bytes(key, key_len, ks);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint64_t v = bswap64(ks[i]);
            memcpy(k_pad + i * 8, &v, 8);
        }
    } else {
        for (int i = 0; i < key_len; i++) k_pad[i] = key[i];
    }

    // inner: H((K ^ 0x36) || "") -> 128 bytes + padding (128 bytes total = 1024 bits)
    uint64_t inner_state[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) inner_state[i] = H512_INIT[i];

    uint64_t blk[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint64_t v;
        memcpy(&v, k_pad + i * 8, 8);
        blk[i] = bswap64(v ^ 0x3636363636363636ULL);
    }
    sha512_transform(inner_state, blk);

    // inner padding block (len = 128 bytes = 1024 bits)
    blk[0] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 1; i < 15; i++) blk[i] = 0ULL;
    blk[15] = 128ULL * 8ULL;
    sha512_transform(inner_state, blk);

    // outer: H((K ^ 0x5c) || inner_hash)
    uint64_t outer_state[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) outer_state[i] = H512_INIT[i];
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint64_t v;
        memcpy(&v, k_pad + i * 8, 8);
        blk[i] = bswap64(v ^ 0x5c5c5c5c5c5c5c5cULL);
    }
    sha512_transform(outer_state, blk);

    // outer second block: inner_state (64 bytes) + 0x80 + zeros + len(192*8 = 1536)
    #pragma unroll
    for (int i = 0; i < 8; i++) blk[i] = inner_state[i];
    blk[8] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 9; i < 15; i++) blk[i] = 0ULL;
    blk[15] = 192ULL * 8ULL;
    sha512_transform(outer_state, blk);

    #pragma unroll
    for (int i = 0; i < 8; i++) out_entropy_words[i] = outer_state[i];
}

// Precompute ipad/opad midstates for 64-byte key (entropy)
__device__ void hmac_midstate_64(const uint64_t key_words[8], uint64_t ipad_state[8], uint64_t opad_state[8]) {
    uint64_t blk[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) ipad_state[i] = H512_INIT[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) blk[i] = key_words[i] ^ 0x3636363636363636ULL;
    #pragma unroll
    for (int i = 8; i < 16; i++) blk[i] = 0x3636363636363636ULL;
    sha512_transform(ipad_state, blk);

    #pragma unroll
    for (int i = 0; i < 8; i++) opad_state[i] = H512_INIT[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) blk[i] = key_words[i] ^ 0x5c5c5c5c5c5c5c5cULL;
    #pragma unroll
    for (int i = 8; i < 16; i++) blk[i] = 0x5c5c5c5c5c5c5c5cULL;
    sha512_transform(opad_state, blk);
}

// Fast HMAC-SHA512 for 64-byte message (8 uint64_t big-endian words) using midstates
__device__ __forceinline__ void hmac_round_64(
    const uint64_t ipad_state[8],
    const uint64_t opad_state[8],
    const uint64_t msg_words[8],
    uint64_t out_words[8]
) {
    uint64_t st[8];
    uint64_t blk[16];

    #pragma unroll
    for (int i = 0; i < 8; i++) st[i] = ipad_state[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) blk[i] = msg_words[i];
    blk[8] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 9; i < 15; i++) blk[i] = 0ULL;
    blk[15] = 192ULL * 8ULL;
    sha512_transform(st, blk);

    #pragma unroll
    for (int i = 0; i < 8; i++) blk[i] = st[i];
    blk[8] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 9; i < 15; i++) blk[i] = 0ULL;
    blk[15] = 192ULL * 8ULL;

    #pragma unroll
    for (int i = 0; i < 8; i++) st[i] = opad_state[i];
    sha512_transform(st, blk);

    #pragma unroll
    for (int i = 0; i < 8; i++) out_words[i] = st[i];
}

// Initial HMAC-SHA512 for short salt (salt_len == 20 bytes: 16B salt + 4B block idx)
__device__ void hmac_salt_20(
    const uint64_t ipad_state[8],
    const uint64_t opad_state[8],
    const uint64_t salt_w0,
    const uint64_t salt_w1,
    const uint64_t salt_w2,
    uint64_t out_words[8]
) {
    uint64_t st[8];
    uint64_t blk[16];

    #pragma unroll
    for (int i = 0; i < 8; i++) st[i] = ipad_state[i];
    blk[0] = salt_w0;
    blk[1] = salt_w1;
    blk[2] = salt_w2; // includes 0x80 padding byte after 20 bytes
    #pragma unroll
    for (int i = 3; i < 15; i++) blk[i] = 0ULL;
    blk[15] = (128ULL + 20ULL) * 8ULL;
    sha512_transform(st, blk);

    #pragma unroll
    for (int i = 0; i < 8; i++) blk[i] = st[i];
    blk[8] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 9; i < 15; i++) blk[i] = 0ULL;
    blk[15] = 192ULL * 8ULL;

    #pragma unroll
    for (int i = 0; i < 8; i++) st[i] = opad_state[i];
    sha512_transform(st, blk);

    #pragma unroll
    for (int i = 0; i < 8; i++) out_words[i] = st[i];
}

__device__ __forceinline__ uint32_t rotl32(uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
}

#define CHACHA_QR(a, b, c, d) \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);

__device__ void chacha12_block(
    uint64_t k0, uint64_t k1, uint64_t k2, uint64_t k3,
    uint64_t tid, uint64_t out[8]
) {
    uint32_t s[16] = {
        0x61707865U, 0x3320646eU, 0x79622d32U, 0x6b206574U,
        (uint32_t)(k0 & 0xffffffffU), (uint32_t)(k0 >> 32),
        (uint32_t)(k1 & 0xffffffffU), (uint32_t)(k1 >> 32),
        (uint32_t)(k2 & 0xffffffffU), (uint32_t)(k2 >> 32),
        (uint32_t)(k3 & 0xffffffffU), (uint32_t)(k3 >> 32),
        (uint32_t)(tid & 0xffffffffU), (uint32_t)(tid >> 32),
        0U, 0U
    };
    uint32_t x[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) x[i] = s[i];

    #pragma unroll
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

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint32_t lo = x[2 * i] + s[2 * i];
        uint32_t hi = x[2 * i + 1] + s[2 * i + 1];
        out[i] = ((uint64_t)hi << 32) | (uint64_t)lo;
    }
}

#undef CHACHA_QR

struct ValidCandidate {
    uint16_t indices[24];
    uint64_t entropy[8];
};

extern "C" __global__ void find_valid_phrases(
    uint64_t k0, uint64_t k1, uint64_t k2, uint64_t k3,
    int total_phrases,
    int max_valid,
    ValidCandidate* __restrict__ out_valid,
    int* __restrict__ out_count
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_phrases) return;

    uint64_t rnd[8];
    chacha12_block(k0, k1, k2, k3, (uint64_t)tid, rnd);

    uint16_t idx[24];
    char phrase[224];
    int pos = 0;

    for (int i = 0; i < 24; i++) {
        int bit_pos = i * 11;
        int w_idx = bit_pos >> 6;
        int shift = bit_pos & 63;
        uint64_t val = rnd[w_idx] >> shift;
        if (shift > 53) {
            val |= rnd[w_idx + 1] << (64 - shift);
        }
        uint16_t w = (uint16_t)(val & 2047ULL);
        idx[i] = w;
        uint8_t wlen = WORD_LENS[w];
        for (int j = 0; j < wlen; j++) {
            phrase[pos++] = WORDS[w][j];
        }
        if (i < 23) phrase[pos++] = ' ';
    }

    uint64_t entropy[8];
    hmac_sha512_empty_msg((const uint8_t*)phrase, pos, entropy);

    uint64_t ipad[8], opad[8];
    hmac_midstate_64(entropy, ipad, opad);

    // "TON seed version" + 0x00000001 (20 bytes) + 0x80
    // 'TON seed' = 0x544f4e2073656564ULL
    // ' version' = 0x2076657273696f6eULL
    // 0x00000001 + 0x80000000 = 0x0000000180000000ULL
    uint64_t u[8], acc[8];
    hmac_salt_20(ipad, opad, 0x544f4e2073656564ULL, 0x2076657273696f6eULL, 0x0000000180000000ULL, u);
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = u[i];

    for (int iter = 1; iter < 390; iter++) {
        hmac_round_64(ipad, opad, u, u);
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[i] ^= u[i];
    }

    // Check first byte == 0x00 (top byte of acc[0] in big-endian)
    if ((acc[0] >> 56) == 0ULL) {
        int slot = atomicAdd(out_count, 1);
        if (slot < max_valid) {
            for (int i = 0; i < 24; i++) out_valid[slot].indices[i] = idx[i];
            #pragma unroll
            for (int i = 0; i < 8; i++) out_valid[slot].entropy[i] = entropy[i];
        }
    }
}

extern "C" __global__ void derive_seeds(
    const ValidCandidate* __restrict__ valid,
    int valid_count,
    uint8_t* __restrict__ out_seeds
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= valid_count) return;

    uint64_t entropy[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) entropy[i] = valid[tid].entropy[i];

    uint64_t ipad[8], opad[8];
    hmac_midstate_64(entropy, ipad, opad);

    // "TON default seed" + 0x00000001 (20 bytes) + 0x80
    // 'TON defa' = 0x544f4e2064656661ULL
    // 'ult seed' = 0x756c742073656564ULL
    // 0x0000000180000000ULL
    uint64_t u[8], acc[8];
    hmac_salt_20(ipad, opad, 0x544f4e2064656661ULL, 0x756c742073656564ULL, 0x0000000180000000ULL, u);
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = u[i];

    for (int iter = 1; iter < 100000; iter++) {
        hmac_round_64(ipad, opad, u, u);
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[i] ^= u[i];
    }

    uint8_t* dst = out_seeds + tid * 32;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t v = bswap64(acc[i]);
        memcpy(dst + i * 8, &v, 8);
    }
}

__constant__ uint32_t K256[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

__device__ uint8_t sha256_first_byte_16(uint64_t e0_be, uint64_t e1_be) {
    uint32_t w[16];
    w[0] = (uint32_t)(e0_be >> 32);
    w[1] = (uint32_t)(e0_be & 0xffffffffU);
    w[2] = (uint32_t)(e1_be >> 32);
    w[3] = (uint32_t)(e1_be & 0xffffffffU);
    w[4] = 0x80000000U;
    for (int i = 5; i < 15; i++) w[i] = 0U;
    w[15] = 128U;

    uint32_t a = 0x6a09e667U, b = 0xbb67ae85U, c = 0x3c6ef372U, d = 0xa54ff53aU;
    uint32_t e = 0x510e527fU, f = 0x9b05688cU, g = 0x1f83d9abU, h = 0x5be0cd19U;

    for (int i = 0; i < 64; i++) {
        uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint32_t w15 = w[(i - 15) & 15];
            uint32_t w2  = w[(i - 2) & 15];
            uint32_t s0 = rotr32(w15, 7) ^ rotr32(w15, 18) ^ (w15 >> 3);
            uint32_t s1 = rotr32(w2, 17) ^ rotr32(w2, 19) ^ (w2 >> 10);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + wi;
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    return (uint8_t)((0x6a09e667U + a) >> 24);
}

__device__ void hmac_sha512_short(
    const uint8_t* key, int key_len,
    const uint8_t* msg, int msg_len,
    uint64_t out_words[8]
) {
    uint8_t k_pad[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) k_pad[i] = 0;
    for (int i = 0; i < key_len; i++) k_pad[i] = key[i];

    uint64_t ipad[8], opad[8], blk[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) { ipad[i] = H512_INIT[i]; opad[i] = H512_INIT[i]; }

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint64_t v;
        memcpy(&v, k_pad + i * 8, 8);
        blk[i] = bswap64(v ^ 0x3636363636363636ULL);
    }
    sha512_transform(ipad, blk);

    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint64_t v;
        memcpy(&v, k_pad + i * 8, 8);
        blk[i] = bswap64(v ^ 0x5c5c5c5c5c5c5c5cULL);
    }
    sha512_transform(opad, blk);

    uint8_t mbuf[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) mbuf[i] = 0;
    for (int i = 0; i < msg_len; i++) mbuf[i] = msg[i];
    mbuf[msg_len] = 0x80;

    #pragma unroll
    for (int i = 0; i < 14; i++) {
        uint64_t v;
        memcpy(&v, mbuf + i * 8, 8);
        blk[i] = bswap64(v);
    }
    blk[14] = 0ULL;
    blk[15] = (uint64_t)(128 + msg_len) * 8ULL;
    sha512_transform(ipad, blk);

    #pragma unroll
    for (int i = 0; i < 8; i++) blk[i] = ipad[i];
    blk[8] = 0x8000000000000000ULL;
    #pragma unroll
    for (int i = 9; i < 15; i++) blk[i] = 0ULL;
    blk[15] = 192ULL * 8ULL;
    sha512_transform(opad, blk);

    #pragma unroll
    for (int i = 0; i < 8; i++) out_words[i] = opad[i];
}

extern "C" __global__ void bip39_12_derive(
    uint64_t k0, uint64_t k1, uint64_t k2, uint64_t k3,
    int total_count,
    uint16_t* __restrict__ out_indices,
    uint8_t* __restrict__ out_keys
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_count) return;

    uint64_t rnd[8];
    chacha12_block(k0, k1, k2, k3, (uint64_t)tid, rnd);
    uint64_t e0 = rnd[0];
    uint64_t e1 = rnd[1];
    uint8_t csum4 = sha256_first_byte_16(e0, e1) >> 4;

    // Split 128+4=132 bits into twelve 11-bit indices
    uint16_t idx[12];
    idx[0]  = (uint16_t)((e0 >> 53) & 2047ULL);
    idx[1]  = (uint16_t)((e0 >> 42) & 2047ULL);
    idx[2]  = (uint16_t)((e0 >> 31) & 2047ULL);
    idx[3]  = (uint16_t)((e0 >> 20) & 2047ULL);
    idx[4]  = (uint16_t)((e0 >> 9)  & 2047ULL);
    idx[5]  = (uint16_t)(((e0 & 511ULL) << 2) | (e1 >> 62));
    idx[6]  = (uint16_t)((e1 >> 51) & 2047ULL);
    idx[7]  = (uint16_t)((e1 >> 40) & 2047ULL);
    idx[8]  = (uint16_t)((e1 >> 29) & 2047ULL);
    idx[9]  = (uint16_t)((e1 >> 18) & 2047ULL);
    idx[10] = (uint16_t)((e1 >> 7)  & 2047ULL);
    idx[11] = (uint16_t)(((e1 & 127ULL) << 4) | csum4);

    uint8_t phrase[128];
    #pragma unroll
    for (int i = 0; i < 128; i++) phrase[i] = 0;
    int pos = 0;
    for (int i = 0; i < 12; i++) {
        uint16_t w = idx[i];
        out_indices[tid * 12 + i] = w;
        uint8_t wlen = WORD_LENS[w];
        for (int j = 0; j < wlen; j++) phrase[pos++] = (uint8_t)WORDS[w][j];
        if (i < 11) phrase[pos++] = ' ';
    }

    // Precompute ipad/opad midstate for phrase (len <= 107 <= 128)
    uint64_t ipad[8], opad[8], blk[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) { ipad[i] = H512_INIT[i]; opad[i] = H512_INIT[i]; }
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint64_t v;
        memcpy(&v, phrase + i * 8, 8);
        blk[i] = bswap64(v ^ 0x3636363636363636ULL);
    }
    sha512_transform(ipad, blk);
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        uint64_t v;
        memcpy(&v, phrase + i * 8, 8);
        blk[i] = bswap64(v ^ 0x5c5c5c5c5c5c5c5cULL);
    }
    sha512_transform(opad, blk);

    // PBKDF2-HMAC-SHA512(phrase, "mnemonic", 2048)
    // "mnemonic" + 0x00000001 (12 bytes) + 0x80
    // 'mnemonic' = 0x6d6e656d6f6e6963ULL
    // 0x0000000180000000ULL
    uint64_t u[8], acc[8];
    {
        uint64_t st[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) st[i] = ipad[i];
        blk[0] = 0x6d6e656d6f6e6963ULL;
        blk[1] = 0x0000000180000000ULL;
        #pragma unroll
        for (int i = 2; i < 15; i++) blk[i] = 0ULL;
        blk[15] = (128ULL + 12ULL) * 8ULL;
        sha512_transform(st, blk);

        #pragma unroll
        for (int i = 0; i < 8; i++) blk[i] = st[i];
        blk[8] = 0x8000000000000000ULL;
        #pragma unroll
        for (int i = 9; i < 15; i++) blk[i] = 0ULL;
        blk[15] = 192ULL * 8ULL;
        #pragma unroll
        for (int i = 0; i < 8; i++) st[i] = opad[i];
        sha512_transform(st, blk);
        #pragma unroll
        for (int i = 0; i < 8; i++) { u[i] = st[i]; acc[i] = st[i]; }
    }

    for (int iter = 1; iter < 2048; iter++) {
        hmac_round_64(ipad, opad, u, u);
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[i] ^= u[i];
    }

    // SLIP-0010 Ed25519: m/44'/607'/0'
    uint8_t bip39_seed[64];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint64_t v = bswap64(acc[i]);
        memcpy(bip39_seed + i * 8, &v, 8);
    }

    const uint8_t master_key[12] = {'e','d','2','5','5','1','9',' ','s','e','e','d'};
    uint64_t I[8];
    hmac_sha512_short(master_key, 12, bip39_seed, 64, I);

    uint8_t key[32], cc[32];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t vk = bswap64(I[i]);
        uint64_t vc = bswap64(I[i + 4]);
        memcpy(key + i * 8, &vk, 8);
        memcpy(cc  + i * 8, &vc, 8);
    }

    for (int p = 0; p < 3; p++) {
        uint8_t data[37];
        data[0] = 0;
        #pragma unroll
        for (int i = 0; i < 32; i++) data[1 + i] = key[i];
        uint32_t idx_be = (p == 0) ? 0x8000002cU : ((p == 1) ? 0x8000025fU : 0x80000000U);
        data[33] = (uint8_t)(idx_be >> 24);
        data[34] = (uint8_t)(idx_be >> 16);
        data[35] = (uint8_t)(idx_be >> 8);
        data[36] = (uint8_t)(idx_be & 0xff);
        hmac_sha512_short(cc, 32, data, 37, I);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint64_t vk = bswap64(I[i]);
            uint64_t vc = bswap64(I[i + 4]);
            memcpy(key + i * 8, &vk, 8);
            memcpy(cc  + i * 8, &vc, 8);
        }
    }

    uint8_t* dst = out_keys + tid * 32;
    #pragma unroll
    for (int i = 0; i < 32; i++) dst[i] = key[i];
}

