#include "features.h"
#include <chrono>

using Clock = chrono::steady_clock;

int main(int argc, char** argv) {
    string cache = argv[1];
    int day = stoi(argv[2]), cutoff = -day*DAY;
    int limit = stoi(argv[3]);
    bool only_public = string(argv[4]) == "public";
    Dataset data(cache, only_public);
    Features features;
    auto start = Clock::now();
    int queries = 0, positives = 0, contacts = 0, base = 0;
    for (int g = 0; g < int(data.sizes.size()); base += data.sizes[g++]) {
        if (!day && data.queries[g].empty()) continue;
        auto d = data.load(g, base, cutoff);
        Retrieval r(d, cutoff);
        for (int k = 0; k < int(d.histories.size()); ++k) {
            auto h = d.histories[k];
            if (!h.size() || d.events[h.end-1].time() < cutoff-DAY/4) continue;
            int anchor = -1;
            if (!day) {
                auto it = d.anchors.find(d.events[h.start].user);
                if (it == d.anchors.end()) continue;
                anchor = it->second;
            }
            r.clear();
            Context q(r, k, cutoff, anchor);
            if (q.anchor < 0) continue;
            ++queries;
            if (day) {
                q.targets(r, k, cutoff);
                // All-zero groups give zero ranking gradients. Keep the denominator.
                if (q.labels.empty()) continue;
                ++positives;
                contacts += q.labels.size();
            }
            auto ids = r.collect(k, q.anchor, q.home, q.seen, limit);
            int rank = 0;
            for (int i : ids) features.write(r, q, i, ++rank);
        }
        if (g%400 == 0) {
            int sec = chrono::duration_cast<chrono::seconds>(Clock::now()-start).count();
            cerr << "T-" << day << " | " << g << " groups | " << queries << " queries | " << sec << "s\n";
        }
    }
    ofstream schema(cache + "/features.txt");
    for (const auto& name : features.names) schema << name << '\n';
    string tag = day ? to_string(day) : (only_public ? "public" : "extra");
    ofstream counts(cache + "/" + tag + ".txt");
    counts << queries << " " << positives << " " << contacts << '\n';
    cerr << "T-" << day << " | " << queries << " queries, " << positives << " with contacts, " << contacts << " targets\n";
}
