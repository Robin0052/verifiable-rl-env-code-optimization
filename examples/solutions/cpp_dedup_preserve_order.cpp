#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n;
    if (!(cin >> n)) return 0;
    unordered_set<string> seen;
    seen.reserve(max(1, n * 2));
    string x;
    for (int i = 0; i < n; ++i) {
        cin >> x;
        if (seen.insert(x).second) cout << x << '\n';
    }
    return 0;
}
