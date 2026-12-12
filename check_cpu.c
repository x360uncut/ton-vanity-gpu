#include <stdint.h>
#include <stdatomic.h>
#include <string.h>
#include <pthread.h>
#include <sodium.h>
#include <openssl/sha.h>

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

static int matches_suffix(const char addr[48], const char *suffix, int slen, int case_sensitive) {
    int off = 48 - slen;
    for (int i = 0; i < slen; i++) {
        char a = addr[off + i];
        char b = suffix[i];
        if (!case_sensitive && a >= 'A' && a <= 'Z') a += 32;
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
    int flags; // bit0: w5, bit1: w4, bit2: uq, bit3: eq, bit4: case_sensitive
    const uint8_t *w5_code_hash;
    uint16_t w5_code_depth;
    const uint8_t *w4_code_hash;
    uint16_t w4_code_depth;
    VanityHit *hits;
    int max_hits;
    atomic_int *hit_count;
} WorkerArgs;

static void check_addr(
    const uint8_t account_id[32], int ver, const WorkerArgs *wa, int idx
) {
    for (int b = 0; b < 2; b++) {
        if (b == 0 && !(wa->flags & 4)) continue;
        if (b == 1 && !(wa->flags & 8)) continue;
        uint8_t raw[36];
        raw[0] = b ? 0x11 : 0x51;
        raw[1] = 0x00;
        memcpy(raw + 2, account_id, 32);
        uint16_t crc = crc16_ccitt(raw, 34);
        raw[34] = (uint8_t)(crc >> 8);
        raw[35] = (uint8_t)(crc & 0xff);
        char b64[48];
        encode_b64url_36(raw, b64);
        if (matches_suffix(b64, wa->suffix, wa->slen, wa->flags & 16)) {
            int slot = atomic_fetch_add_explicit(wa->hit_count, 1, memory_order_relaxed);
            if (slot < wa->max_hits) {
                wa->hits[slot].idx = idx;
                wa->hits[slot].ver = ver;
                wa->hits[slot].bounce = b;
            }
        }
    }
}

static void *worker_fn(void *arg) {
    WorkerArgs *wa = (WorkerArgs *)arg;
    for (int idx = wa->start; idx < wa->end; idx++) {
        if (atomic_load_explicit(wa->hit_count, memory_order_relaxed) >= wa->max_hits) break;
        uint8_t pk[32], sk[64];
        crypto_sign_ed25519_seed_keypair(pk, sk, wa->seeds + (size_t)idx * 32);

        if (wa->flags & 1) {
            uint8_t buf[43] = {0x00, 0x51, 0x80, 0x00, 0x00, 0x00, 0x3f, 0xff, 0xff, 0x88};
            buf[10] = 0x80 | (pk[0] >> 1);
            for (int i = 1; i < 32; i++) buf[10 + i] = ((pk[i - 1] & 1) << 7) | (pk[i] >> 1);
            buf[42] = ((pk[31] & 1) << 7) | 0x20;
            uint8_t dhash[32], acc[32];
            SHA256(buf, 43, dhash);
            uint8_t si[71];
            si[0] = 0x02; si[1] = 0x01; si[2] = 0x34;
            si[3] = (uint8_t)(wa->w5_code_depth >> 8); si[4] = (uint8_t)(wa->w5_code_depth & 0xff);
            si[5] = 0; si[6] = 0;
            memcpy(si + 7, wa->w5_code_hash, 32);
            memcpy(si + 39, dhash, 32);
            SHA256(si, 71, acc);
            check_addr(acc, 5, wa, idx);
        }

        if (wa->flags & 2) {
            uint8_t buf[43] = {0x00, 0x51, 0x00, 0x00, 0x00, 0x00, 0x29, 0xa9, 0xa3, 0x17};
            memcpy(buf + 10, pk, 32);
            buf[42] = 0x40;
            uint8_t dhash[32], acc[32];
            SHA256(buf, 43, dhash);
            uint8_t si[71];
            si[0] = 0x02; si[1] = 0x01; si[2] = 0x34;
            si[3] = (uint8_t)(wa->w4_code_depth >> 8); si[4] = (uint8_t)(wa->w4_code_depth & 0xff);
            si[5] = 0; si[6] = 0;
            memcpy(si + 7, wa->w4_code_hash, 32);
            memcpy(si + 39, dhash, 32);
            SHA256(si, 71, acc);
            check_addr(acc, 4, wa, idx);
        }
    }
    return NULL;
}

int check_batch_mt(
    const uint8_t *seeds, int count,
    const char *suffix, int slen, int flags,
    const uint8_t *w5_code_hash, uint16_t w5_code_depth,
    const uint8_t *w4_code_hash, uint16_t w4_code_depth,
    int nthreads, VanityHit *out_hits, int max_hits
) {
    if (slen <= 0 || slen > 48 || count < 0 || max_hits <= 0) return -3;
    if (count == 0) return 0;
    if (sodium_init() < 0) return -2;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;
    if (nthreads > count) nthreads = count;

    atomic_int hit_count = 0;
    pthread_t th[32];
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
            seeds, s, e, suffix, slen, flags,
            w5_code_hash, w5_code_depth, w4_code_hash, w4_code_depth,
            out_hits, max_hits, &hit_count
        };
        if (pthread_create(&th[created], NULL, worker_fn, &args[created]) != 0) {
            err = -4;
            break;
        }
        created++;
    }
    for (int t = 0; t < created; t++) pthread_join(th[t], NULL);
    if (err != 0) return err;

    int total = atomic_load_explicit(&hit_count, memory_order_relaxed);
    return (total > max_hits) ? max_hits : total;
}
