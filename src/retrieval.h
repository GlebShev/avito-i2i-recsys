#pragma once
#include "item2vec.h"

float time_decay(int seconds, int scale) { return expf(-float(seconds) / scale); }

struct Stats {
    int views = 0, fav = 0, msg = 0, users = 0;
    int v15 = 0, v1 = 0, v6 = 0, v24 = 0, v7d = 0;
    int f24 = 0, f7d = 0, m24 = 0, m7d = 0;
    int first = 0, last = 30*DAY, last_msg = 30*DAY, last_fav = 30*DAY;
    int last_user = -1;
    float popularity = 0, trending = 0;
    vector<int> audience;

    void add(int k, int age, int type) {
        first = max(first, age);
        last = min(last, age);
        if (type == VIEW) {
            ++views;
            v15 += age <= 900;
            v1 += age <= 3600;
            v6 += age <= DAY/4;
            v24 += age <= DAY;
            v7d += age <= 7*DAY;
        } else if (type == FAV) {
            ++fav;
            f24 += age <= DAY;
            f7d += age <= 7*DAY;
            last_fav = min(last_fav, age);
        } else {
            ++msg;
            m24 += age <= DAY;
            m7d += age <= 7*DAY;
            last_msg = min(last_msg, age);
        }
        // Events are ordered by buyer, so each buyer occupies one slot.
        if (k != last_user) {
            last_user = k;
            ++users;
            audience.push_back(k);
        }
    }

    void finish() {
        trending = (v15 * 3.f + v1 + v6*.8f + v24*.2f + 3.f*f24 + 6.f*m24 + .01f*v7d)
                 * (1 + 12.f*(msg+.3f)/(views+10)) / powf((first+2400)/86400.f,.45f)
                 * (1 + time_decay(last, 7200));
        float hot = v1*2.f + v6 + v24*.6f + v7d*.085f + views*.012f;
        float contact = 9*m24 + 1.8f*m7d + .5f*msg + 1.6f*f24 + .36f*f7d + .08f*fav;
        popularity = (hot + contact) * (1 + .8f*time_decay(last, DAY/2))
                   * (1 + 6.f*(msg+.5f)/(views+10));
    }
};

struct Activity {
    int n = 0, fav = 0, msg = 0, first = 0, last = 30*DAY;
    int favorites_since = 0, messages_since = 0, previous = 30*DAY;
    int recent = 0, rank = 0, dwell = 0, last_fav = 30*DAY, last_view = 30*DAY;
    int sessions = 0, days = 0, last_gap = 0, max_gap = 0;
    void add(int action, int age, int pos, int gap) {
        sessions += !rank || age-first > 1800;
        days += !rank || age/DAY != first/DAY;
        if (!rank) rank = pos;
        else if (previous == 30*DAY) previous = age;
        first = age;
        last = min(last, age);
        if (action == VIEW) {
            if (!n) last_gap = gap;
            max_gap = max(max_gap, gap);
            ++n;
            recent += age <= DAY;
            dwell += gap;
            last_view = min(age, last_view);
        } else if (action == FAV) {
            ++fav;
            last_fav = min(age, last_fav);
        } else ++msg;
    }
    float score() const {
        return (3.f*min(1,fav) + min(5,n) + 2*recent + 2.f) / (1 + last/86400.f);
    }
};

struct Candidate {
    Activity a;
    int fresh = 0, global = 0, local = 0, home = 0, personal = 0, graph = 0;
    float co = 0, direct = 0, from_anchor = 0, to_msg = 0, to_fav = 0;
    float near = 0, best = 0, cf = 0, anchor_msg = 0;
    int paths = 0, buyers = 0, last_buyer = -1;
    int seeds = 0, last_seed = -1, anchor_users = 0, age = 30*DAY;
    float recent = 0, close = 0, similarity = 0, max_sim = 0;
    bool touched = false;

    float priority() const {
        float local_score = local ? 1.4f/(local+14) : 0;
        float region_score = global ? .85f/(global+16) : 0;
        return .72f*local_score + .64f*region_score + (fresh ? 1.1f/(fresh+14) : 0) + (home ? .6f/(home+20) : 0)
             + (graph ? 2.8f/(graph+10) : 0) + (personal ? 3.8f/(personal+8) : 0);
    }
};

template<class Score>
void take_top(vector<int>& ids, int n, Score score) {
    auto better = [&](int a, int b) {
        auto sa = score(a), sb = score(b);
        return sa == sb ? a < b : sa > sb;
    };
    n = min(n, int(ids.size()));
    partial_sort(ids.begin(), ids.begin()+n, ids.end(), better);
    ids.resize(n);
}

struct Retrieval {
    const Group& d;
    vector<Stats> stats;
    vector<int> popular;
    unordered_map<int, vector<int>> trending;
    unordered_map<int, vector<int>> by_location;
    vector<Candidate> pool;
    vector<int> touched;
    Item2Vec embedding;

    Retrieval(const Group& data, int cutoff): d(data), stats(d.items.size()), pool(d.items.size()) {
        for (int k = 0; k < int(d.histories.size()); ++k) {
            auto h = d.histories[k];
            for (int j = h.start; j < h.end; ++j) {
                auto e = d.events[j];
                stats[e.item].add(k, cutoff-e.time(), e.type());
            }
        }
        embedding.fit(d);
        popular.resize(stats.size());
        iota(popular.begin(), popular.end(), 0);
        for (int i : popular) {
            stats[i].finish();
            by_location[d.items[i].loc].push_back(i);
        }
        auto score = [&](int i) { return stats[i].popularity; };
        take_top(popular, 160, score);
        trending = by_location;
        for (auto& entry : by_location) take_top(entry.second, 120, score);
        for (auto& entry : trending) take_top(entry.second, 120, [&](int i) {return stats[i].trending;});
    }

    Candidate& get(int id) {
        auto& c = pool[id];
        if (!c.touched) {
            touched.push_back(id);
            c.touched = true;
        }
        return c;
    }

    void clear() {
        for (int i : touched) pool[i] = {};
        touched.clear();
    }

    // Traverse item -> other buyers -> nearby items, giving more weight to
    // short sessions and to contacts that follow the seed view.
    void expand(int seed, int self, bool anchor, float strength) {
        auto& users = stats[seed].audience;
        int n = users.size(), cap = anchor ? 360 : 70;
        float norm = strength / sqrtf(4.f + min(n, cap));
        for (int u = 0; u < min(n, cap); ++u) {
            int k = users[int64_t(u)*n/min(n, cap)];
            if (k == self) continue;
            auto h = d.histories[k];
            if (h.size() < 2) continue;
            int pivot = h.end-1;
            while (d.events[pivot].item != seed) --pivot;
            int t = d.events[pivot].time();
            int age = abs(d.events[d.histories[self].end-1].time()-t);
            float recency = 1.f/(1.f + age/86400.f);
            float base = norm / sqrtf(3.f + h.size());
            for (int j = max(h.start, pivot-20); j < min(h.end, pivot+31); ++j) {
                auto e = d.events[j];
                if (e.item == seed) continue;
                int dt = e.time()-t;
                if (abs(dt) > 7*DAY) continue;
                float proximity = 1.f/(1+abs(j-pivot)) + 600.f/(600+abs(dt));
                float w = base*(.08f+proximity);
                auto& c = get(e.item);
                if (c.last_seed != seed) {
                    ++c.seeds;
                    c.last_seed = seed;
                }
                c.age = min(c.age, age);
                c.recent += w*recency;
                c.close += abs(j-pivot) == 1 ? base : 0;
                c.co += w;
                c.from_anchor += anchor ? w : 0;
                c.direct += dt >= 0 ? w : 0;
                c.near += abs(dt) <= 120 ? w : 0;
                c.best = max(c.best, w);
                c.paths++;
                if (c.last_buyer != k) {
                    c.buyers++;
                    c.anchor_users += anchor;
                    float sim = 1.f/sqrtf((4.f+stats[e.item].users)*(4.f+n));
                    c.similarity += sim;
                    c.max_sim = max(c.max_sim, sim);
                    c.last_buyer = k;
                }
                if (e.type() == MESSAGE) {
                    c.to_msg += (dt >= 0 ? 2 : 1)*w;
                    if (anchor) c.anchor_msg += w;
                }
                if (e.type() == FAV) c.to_fav += w;
            }
        }
    }

    vector<int> collect(int self, int anchor, int home, const vector<int>& seen, int limit) {
        auto place = [&](const vector<int>& ids, int Candidate::*field) {
            for (int j = 0; j < int(ids.size()); ++j) get(ids[j]).*field = j+1;
        };
        place(popular, &Candidate::global);
        int loc = d.items[anchor].loc;
        place(by_location.at(loc), &Candidate::local);
        place(trending.at(loc), &Candidate::fresh);
        if (home != loc) place(by_location.at(home), &Candidate::home);

        vector<int> personal;
        for (int i : seen)
            if (i != anchor && !pool[i].a.msg) personal.push_back(i);
        take_top(personal, limit, [&](int i) { return pool[i].a.score(); });
        place(personal, &Candidate::personal);

        expand(anchor, self, true, 1.f);
        int used = 0;
        for (int i : seen) {
            if (i == anchor) continue;
            expand(i, self, false, .65f/(1+used*.35f));
            if (++used == 7) break;
        }
        vector<int> graph, ids;
        for (int i : touched) {
            auto& c = pool[i];
            if (i == anchor || c.a.msg) continue;
            if (c.paths) {
                c.cf = (c.co + .6f*c.direct + 4*c.to_msg + c.to_fav + .5f*c.near)
                     / sqrtf(10.f + stats[i].users) * (d.items[i].loc == loc ? 1.5f : 1.f);
                c.cf *= (1.f + 6.f*c.recent/(.00001f+c.co)) * (1.f + .2f*c.seeds)
                      * (1.f + .45f*time_decay(stats[i].last, DAY/2));
                graph.push_back(i);
            }
            ids.push_back(i);
        }
        take_top(graph, limit, [&](int i) { return pool[i].cf; });
        place(graph, &Candidate::graph);
        take_top(ids, limit, [&](int i) { return pool[i].priority(); });
        return ids;
    }
};
