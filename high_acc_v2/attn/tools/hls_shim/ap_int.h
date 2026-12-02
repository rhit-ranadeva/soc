// ap_int.h - MINIMAL host-side stand-in for the Vitis HLS arbitrary precision integers.
//
// Purpose: run the C simulation of qwen_accel.cpp with a plain g++ (see tools/csim_wsl.sh) so
// that the kernel and its testbench are compiled and exercised BEFORE they go to Vitis HLS.
// Vitis HLS never sees this directory: run_hls.tcl does not add it to the include path.
//
// Only the subset used by the kernel is implemented, with the same bit-level semantics:
//   * ap_uint<W> / ap_int<W>, any W, stored canonically (bits above W are zero)
//   * construction/assignment from built-in integers (sign extended) and from other ap types
//     (sign extended if the source is signed, truncated if narrower)
//   * range(hi, lo) read and write, operator[] (bit), to_uint/to_int/to_uint64/to_int64
//   * << and >> by a built-in integer, | & ^ ~, == != < > <= >=, * (full width result)
#ifndef QW_SHIM_AP_INT_H
#define QW_SHIM_AP_INT_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>

template <int W, bool S> struct ap_base;
template <int W, bool S> struct ap_range_ref;
template <int W, bool S> struct ap_bit_ref;

namespace qw_shim {

// copy len bits starting at bit lo of src into dst (ndst limbs, zero padded)
static inline void get_bits(const uint64_t *src, int nsrc, int lo, int len, uint64_t *dst, int ndst) {
    for (int j = 0; j < ndst; ++j) dst[j] = 0;
    for (int k = 0; k < len; k += 64) {
        const int b = lo + k;
        const int li = b >> 6, sh = b & 63;
        uint64_t v = li < nsrc ? (src[li] >> sh) : 0;
        if (sh && li + 1 < nsrc) v |= src[li + 1] << (64 - sh);
        const int n = len - k < 64 ? len - k : 64;
        if (n < 64) v &= (((uint64_t)1) << n) - 1;
        if ((k >> 6) < ndst) dst[k >> 6] = v;
    }
}

// write len bits from src (ceil(len/64) limbs) into dst at bit lo
static inline void set_bits(uint64_t *dst, int ndst, int lo, int len, const uint64_t *src) {
    for (int k = 0; k < len; k += 64) {
        const int n = len - k < 64 ? len - k : 64;
        const uint64_t m = n < 64 ? ((((uint64_t)1) << n) - 1) : ~(uint64_t)0;
        const uint64_t v = src[k >> 6] & m;
        const int b = lo + k;
        const int li = b >> 6, sh = b & 63;
        if (li < ndst) dst[li] = (dst[li] & ~(m << sh)) | (v << sh);
        if (sh && n + sh > 64 && li + 1 < ndst)
            dst[li + 1] = (dst[li + 1] & ~(m >> (64 - sh))) | (v >> (64 - sh));
    }
}

static inline void shl_limbs(const uint64_t *a, int n, long sh, uint64_t *r) {
    if (sh < 0) sh = 0;
    const long ls = sh >> 6, bs = sh & 63;
    for (int i = n - 1; i >= 0; --i) {
        uint64_t v = 0;
        const long s = i - ls;
        if (s >= 0) {
            v = a[s] << bs;
            if (bs && s - 1 >= 0) v |= a[s - 1] >> (64 - bs);
        }
        r[i] = v;
    }
}

static inline void shr_limbs(const uint64_t *a, int n, long sh, uint64_t *r) {
    if (sh < 0) sh = 0;
    const long ls = sh >> 6, bs = sh & 63;
    for (int i = 0; i < n; ++i) {
        uint64_t v = 0;
        const long s = i + ls;
        if (s < n) {
            v = a[s] >> bs;
            if (bs && s + 1 < n) v |= a[s + 1] << (64 - bs);
        }
        r[i] = v;
    }
}

}  // namespace qw_shim

template <int W, bool S>
struct ap_base {
    enum { NW = (W + 63) / 64 };
    uint64_t w[NW];

    void norm() {
        if (W & 63) w[NW - 1] &= (((uint64_t)1) << (W & 63)) - 1;
    }
    bool bit(int i) const { return (w[i >> 6] >> (i & 63)) & 1; }

    ap_base() {
        for (int i = 0; i < NW; ++i) w[i] = 0;
    }
    template <typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
    ap_base(T v) {
        for (int i = 0; i < NW; ++i) w[i] = 0;
        if (std::is_signed<T>::value) {
            const int64_t s = (int64_t)v;
            const uint64_t ext = s < 0 ? ~(uint64_t)0 : 0;
            w[0] = (uint64_t)s;
            for (int i = 1; i < NW; ++i) w[i] = ext;
        } else {
            w[0] = (uint64_t)v;
        }
        norm();
    }
    template <int W2, bool S2>
    ap_base(const ap_base<W2, S2> &o) {
        from(o);
    }
    template <int W2, bool S2>
    ap_base &operator=(const ap_base<W2, S2> &o) {
        from(o);
        return *this;
    }
    template <int W2, bool S2>
    void from(const ap_base<W2, S2> &o) {
        enum { N2 = ap_base<W2, S2>::NW };
        uint64_t t[NW];
        for (int i = 0; i < NW; ++i) t[i] = i < (int)N2 ? o.w[i] : 0;
        if (S2 && W2 < W && o.bit(W2 - 1)) {
            const int lim = W2 >> 6, r = W2 & 63;
            int i = lim;
            if (r) {
                t[lim] |= ~(uint64_t)0 << r;
                ++i;
            }
            for (; i < NW; ++i) t[i] = ~(uint64_t)0;
        }
        for (int i = 0; i < NW; ++i) w[i] = t[i];
        norm();
    }

    uint64_t to_uint64() const { return w[0]; }
    uint32_t to_uint() const { return (uint32_t)w[0]; }
    int64_t to_int64() const {
        if (W >= 64) return (int64_t)w[0];
        const uint64_t v = w[0];
        if (S && ((v >> (W - 1)) & 1)) return (int64_t)(v | (~(uint64_t)0 << W));
        return (int64_t)v;
    }
    int to_int() const { return (int)to_int64(); }

    ap_range_ref<W, S> range(int hi, int lo) { return ap_range_ref<W, S>(this, hi, lo); }
    ap_range_ref<W, S> range(int hi, int lo) const {
        return ap_range_ref<W, S>(const_cast<ap_base *>(this), hi, lo);
    }
    ap_bit_ref<W, S> operator[](int i) { return ap_bit_ref<W, S>(this, i); }
    bool operator[](int i) const { return bit(i); }
};

template <int W> using ap_uint = ap_base<W, false>;
template <int W> using ap_int = ap_base<W, true>;

template <int W, bool S>
struct ap_range_ref {
    ap_base<W, S> *p;
    int hi, lo;
    ap_range_ref(ap_base<W, S> *pp, int h, int l) : p(pp), hi(h), lo(l) {
        if (hi < lo || lo < 0 || hi >= W) {
            fprintf(stderr, "ap shim: bad range(%d,%d) on a %d bit value\n", hi, lo, W);
            abort();
        }
    }
    ap_range_ref(const ap_range_ref &o) : p(o.p), hi(o.hi), lo(o.lo) {}
    int len() const { return hi - lo + 1; }

    template <int W2, bool S2>
    operator ap_base<W2, S2>() const {
        ap_base<W2, S2> r;
        qw_shim::get_bits(p->w, (int)ap_base<W, S>::NW, lo, len() < W2 ? len() : W2, r.w, (int)ap_base<W2, S2>::NW);
        r.norm();
        return r;
    }
    uint64_t to_uint64() const {
        uint64_t t[ap_base<W, S>::NW];
        qw_shim::get_bits(p->w, (int)ap_base<W, S>::NW, lo, len() < 64 ? len() : 64, t, (int)ap_base<W, S>::NW);
        return t[0];
    }
    uint32_t to_uint() const { return (uint32_t)to_uint64(); }

    template <typename T>
    ap_range_ref &operator=(const T &v) {
        ap_base<W, false> tmp(v);
        qw_shim::set_bits(p->w, (int)ap_base<W, S>::NW, lo, len(), tmp.w);
        p->norm();
        return *this;
    }
    ap_range_ref &operator=(const ap_range_ref &o) {
        ap_base<W, false> tmp(static_cast<ap_base<W, false>>(o));
        qw_shim::set_bits(p->w, (int)ap_base<W, S>::NW, lo, len(), tmp.w);
        p->norm();
        return *this;
    }
};

template <int W, bool S>
struct ap_bit_ref {
    ap_base<W, S> *p;
    int i;
    ap_bit_ref(ap_base<W, S> *pp, int ii) : p(pp), i(ii) {
        if (i < 0 || i >= W) {
            fprintf(stderr, "ap shim: bad bit %d on a %d bit value\n", i, W);
            abort();
        }
    }
    ap_bit_ref(const ap_bit_ref &o) : p(o.p), i(o.i) {}
    operator bool() const { return p->bit(i); }
    ap_bit_ref &operator=(bool v) {
        const uint64_t m = ((uint64_t)1) << (i & 63);
        if (v) p->w[i >> 6] |= m;
        else p->w[i >> 6] &= ~m;
        return *this;
    }
    ap_bit_ref &operator=(const ap_bit_ref &o) { return *this = (bool)o; }
};

// ---- shifts (result has the width of the left operand, bits shifted out are lost)
template <int W, bool S, typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
ap_base<W, S> operator<<(const ap_base<W, S> &a, T n) {
    ap_base<W, S> r;
    qw_shim::shl_limbs(a.w, (int)ap_base<W, S>::NW, (long)n, r.w);
    r.norm();
    return r;
}
template <int W, bool S, typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
ap_base<W, S> operator>>(const ap_base<W, S> &a, T n) {
    ap_base<W, S> r;
    qw_shim::shr_limbs(a.w, (int)ap_base<W, S>::NW, (long)n, r.w);
    if (S && a.bit(W - 1)) {                    // arithmetic shift: fill with the sign
        long s = (long)n > W ? W : (long)n;
        for (long b = W - s; b < W; ++b) r.w[b >> 6] |= ((uint64_t)1) << (b & 63);
    }
    r.norm();
    return r;
}
template <int W, bool S, typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
ap_base<W, S> &operator<<=(ap_base<W, S> &a, T n) { a = a << n; return a; }
template <int W, bool S, typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
ap_base<W, S> &operator>>=(ap_base<W, S> &a, T n) { a = a >> n; return a; }

// ---- bitwise
#define QW_SHIM_BITOP(OP)                                                                           \
    template <int W1, bool S1, int W2, bool S2>                                                     \
    ap_base<(W1 > W2 ? W1 : W2), (S1 && S2)> operator OP(const ap_base<W1, S1> &a,                  \
                                                         const ap_base<W2, S2> &b) {                \
        typedef ap_base<(W1 > W2 ? W1 : W2), (S1 && S2)> R;                                         \
        R x(a), y(b), r;                                                                            \
        for (int i = 0; i < (int)R::NW; ++i) r.w[i] = x.w[i] OP y.w[i];                             \
        r.norm();                                                                                   \
        return r;                                                                                   \
    }
QW_SHIM_BITOP(|)
QW_SHIM_BITOP(&)
QW_SHIM_BITOP(^)
#undef QW_SHIM_BITOP

template <int W, bool S>
ap_base<W, S> &operator|=(ap_base<W, S> &a, const ap_base<W, S> &b) { a = a | b; return a; }
template <int W, bool S>
ap_base<W, S> &operator&=(ap_base<W, S> &a, const ap_base<W, S> &b) { a = a & b; return a; }

template <int W, bool S>
ap_base<W, S> operator~(const ap_base<W, S> &a) {
    ap_base<W, S> r;
    for (int i = 0; i < (int)ap_base<W, S>::NW; ++i) r.w[i] = ~a.w[i];
    r.norm();
    return r;
}

// ---- multiplication: full width result (W1 + W2 bits), at most 64 bits supported
template <int W1, bool S1, int W2, bool S2>
ap_base<W1 + W2, (S1 || S2)> operator*(const ap_base<W1, S1> &a, const ap_base<W2, S2> &b) {
    static_assert(W1 + W2 <= 64, "shim multiplication supports at most 64 result bits");
    if (S1 || S2) return ap_base<W1 + W2, true>((int64_t)(a.to_int64() * b.to_int64()));
    return ap_base<W1 + W2, false>((uint64_t)(a.to_uint64() * b.to_uint64()));
}


// ---- addition / subtraction: result one bit wider than the wider operand (as in Vitis ap_int),
// at most 63 bit operands supported
template <int W1, bool S1, int W2, bool S2>
ap_base<((W1 > W2 ? W1 : W2) + 1), (S1 || S2)> operator+(const ap_base<W1, S1> &a, const ap_base<W2, S2> &b) {
    static_assert((W1 > W2 ? W1 : W2) + 1 <= 64, "shim addition supports at most 64 result bits");
    if (S1 || S2) return ap_base<((W1 > W2 ? W1 : W2) + 1), true>((int64_t)(a.to_int64() + b.to_int64()));
    return ap_base<((W1 > W2 ? W1 : W2) + 1), false>((uint64_t)(a.to_uint64() + b.to_uint64()));
}
template <int W1, bool S1, int W2, bool S2>
ap_base<((W1 > W2 ? W1 : W2) + 1), (S1 || S2)> operator-(const ap_base<W1, S1> &a, const ap_base<W2, S2> &b) {
    static_assert((W1 > W2 ? W1 : W2) + 1 <= 64, "shim subtraction supports at most 64 result bits");
    if (S1 || S2) return ap_base<((W1 > W2 ? W1 : W2) + 1), true>((int64_t)(a.to_int64() - b.to_int64()));
    return ap_base<((W1 > W2 ? W1 : W2) + 1), false>((uint64_t)(a.to_uint64() - b.to_uint64()));
}
template <int W, bool S>
ap_base<W + 1, true> operator-(const ap_base<W, S> &a) {
    return ap_base<W + 1, true>((int64_t)(-a.to_int64()));
}

// ---- comparisons
template <int W, bool S>
int qw_shim_cmp(const ap_base<W, S> &a, const ap_base<W, S> &b) {
    if (S && a.bit(W - 1) != b.bit(W - 1)) return a.bit(W - 1) ? -1 : 1;
    for (int i = (int)ap_base<W, S>::NW - 1; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
    }
    return 0;
}
template <int W, bool S> bool operator==(const ap_base<W, S> &a, const ap_base<W, S> &b) { return qw_shim_cmp(a, b) == 0; }
template <int W, bool S> bool operator!=(const ap_base<W, S> &a, const ap_base<W, S> &b) { return qw_shim_cmp(a, b) != 0; }
template <int W, bool S> bool operator<(const ap_base<W, S> &a, const ap_base<W, S> &b) { return qw_shim_cmp(a, b) < 0; }
template <int W, bool S> bool operator>(const ap_base<W, S> &a, const ap_base<W, S> &b) { return qw_shim_cmp(a, b) > 0; }
template <int W, bool S> bool operator<=(const ap_base<W, S> &a, const ap_base<W, S> &b) { return qw_shim_cmp(a, b) <= 0; }
template <int W, bool S> bool operator>=(const ap_base<W, S> &a, const ap_base<W, S> &b) { return qw_shim_cmp(a, b) >= 0; }
#define QW_SHIM_CMPI(OP)                                                                            \
    template <int W, bool S, typename T, typename std::enable_if<std::is_integral<T>::value, int>::type = 0> \
    bool operator OP(const ap_base<W, S> &a, T v) { return a OP ap_base<W, S>(v); }
QW_SHIM_CMPI(==)
QW_SHIM_CMPI(!=)
QW_SHIM_CMPI(<)
QW_SHIM_CMPI(>)
QW_SHIM_CMPI(<=)
QW_SHIM_CMPI(>=)
#undef QW_SHIM_CMPI

#endif
