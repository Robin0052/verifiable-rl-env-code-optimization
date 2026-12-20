#include <bits/stdc++.h>
using namespace std;

// Fast scanner over stdin (fread) instead of iostream extraction.
struct FastIn {
    static const int BUFSIZE = 1 << 20;
    char buf[BUFSIZE];
    int idx, size;
    FastIn() : idx(0), size(0) {}
    inline char getChar() {
        if (idx >= size) {
            size = fread(buf, 1, BUFSIZE, stdin);
            idx = 0;
            if (size == 0) return 0;
        }
        return buf[idx++];
    }
    template <typename T>
    bool nextInt(T &out) {
        char c; T sign = 1; T val = 0;
        c = getChar();
        if (!c) return false;
        while (c != '-' && (c < '0' || c > '9')) {
            c = getChar();
            if (!c) return false;
        }
        if (c == '-') { sign = -1; c = getChar(); }
        for (; c >= '0' && c <= '9'; c = getChar())
            val = val * 10 + (c - '0');
        out = val * sign;
        return true;
    }
} in;

int main() {
    long long n, x, total = 0;
    if (!in.nextInt(n)) return 0;
    for (long long i = 0; i < n; ++i) {
        in.nextInt(x);
        if ((x & 1LL) == 0) total += x;
    }
    printf("%lld\n", total);
    return 0;
}
