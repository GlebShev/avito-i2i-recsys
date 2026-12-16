#pragma once
#include "retrieval.h"

struct Context {
    int user, anchor, age, home, size, messages = 0, favorites = 0, recent = 0;
    vector<int> seen, labels;
    map<int, int> locations;
    int last_message = 30*DAY, last_favorite = 30*DAY;
    int visited = 0, repeated = 0, liked = 0, last_session = 0;

    Context(Retrieval& r, int k, int cutoff, int a): anchor(a) {
        const auto& d = r.d;
        auto h = d.histories[k];
        user = d.events[h.start].user;
        size = h.size();
        int max_count = 0;
        for (int j = h.end-1; j >= h.start; --j) {
            auto e = d.events[j];
            auto& profile = r.get(e.item).a;
            int dt = cutoff - e.time();
            if (!profile.rank) {
                seen.push_back(e.item);
                profile.messages_since = messages;
                profile.favorites_since = favorites;
            }
            if (e.type() == MESSAGE) last_message = min(last_message, dt);
            if (e.type() == FAV) last_favorite = min(last_favorite, dt);
            int gap = j+1 < h.end ? d.events[j+1].time()-e.time() : 0;
            profile.add(e.type(), dt, h.end-j, gap > 600 ? 0 : gap);
            messages += e.type() == MESSAGE;
            favorites += e.type() == FAV;
            recent += dt <= DAY;
            int loc = d.items[e.item].loc;
            if (++locations[loc] > max_count) {
                max_count = locations[loc];
                home = loc;
            }
            if (anchor < 0 && e.type() == VIEW && dt <= DAY/4) anchor = e.item;
        }
        if (anchor >= 0) {
            age = r.pool[anchor].a.last_view;
            for (int i : seen) {
                const auto& a = r.pool[i].a;
                if (i == anchor || a.msg) continue;
                ++visited;
                repeated += a.n >= 2;
                liked += a.fav > 0;
                last_session += abs(a.last-age) < 1800;
            }
        }
    }

    void targets(const Retrieval& r, int k, int cutoff) {
        const auto& d = r.d;
        for (int j = d.histories[k].end; j < int(d.events.size()); ++j) {
            auto e = d.events[j];
            if (e.user != user || e.time() >= cutoff+DAY) break;
            if (e.type() == MESSAGE && e.item != anchor && !r.pool[e.item].a.msg)
                labels.push_back(e.item);
        }
        sort(labels.begin(), labels.end());
        labels.erase(unique(labels.begin(), labels.end()), labels.end());
    }
};

struct Output {
    int user, anchor, item, label, total;
    float x[128];
};

struct Features {
    Output row;
    int count = 0;
    vector<string> names;

    void add(const char* name, float value) {
        if (count == int(names.size())) names.emplace_back(name);
        row.x[count++] = value;
    }

    void write(const Retrieval& r, const Context& q, int i, int rank) {
        const auto& items = r.d.items;
        const auto& s = r.stats[i];
        const auto& c = r.pool[i];
        const auto& a = c.a;
        const auto& anchor = r.pool[q.anchor].a;
        const auto& base = r.stats[q.anchor];
        int loc = items[i].loc;
        auto it = q.locations.find(loc);
        int nloc = it != q.locations.end() ? it->second : 0;
        row.user = q.user;
        row.anchor = items[q.anchor].id;
        row.item = items[i].id;
        row.label = binary_search(q.labels.begin(), q.labels.end(), i);
        row.total = q.labels.size();
        count = 0;

        add("retrieval", rank);
        add("personal", c.personal);
        add("local", c.local);
        add("region", c.global);
        add("usual_location", c.home);
        add("graph", c.graph);
        add("same_location", loc == items[q.anchor].loc);
        add("location_share", float(nloc)/q.size);
        add("home", loc == q.home);

        add("events", q.size);
        add("unique", q.seen.size());
        add("user_messages", q.messages);
        add("user_favorites", q.favorites);
        add("user_recent", q.recent);
        add("locations", q.locations.size());
        add("catalog_size", items.size());
        add("anchor_age", q.age);
        add("anchor_views", anchor.n);
        add("anchor_favorite", anchor.fav);
        add("anchor_contact", anchor.msg);
        add("anchor_users", base.users);
        add("anchor_cr", (base.msg+.3f)/(base.users+10));
        add("anchor_first", base.first);

        add("views", a.n);
        add("favorite", a.fav);
        add("recent", a.recent);
        add("dwell", a.dwell);
        add("sessions", a.sessions);
        add("days", a.days);
        add("position", a.rank);
        add("last", a.last);
        add("first", a.first);
        add("last_fav", a.last_fav);
        add("last_view", a.last_view);
        add("after_fav", a.fav && a.last_view < a.last_fav);
        add("elapsed", a.first-a.last);
        add("to_anchor", a.last-q.age);
        add("personal_score", a.rank ? a.score() : 0.f);
        add("share_views", float(a.n)/q.size);

        add("paths", c.paths);
        add("path_users", c.buyers);
        add("co", c.co);
        add("direct", c.direct);
        add("co_anchor", c.from_anchor);
        add("co_msg", c.to_msg);
        add("co_fav", c.to_fav);
        add("anchor_msg", c.anchor_msg);
        add("near", c.near);
        add("best", c.best);
        add("cf", c.cf);
        add("co_rate", c.co/(s.users+1));
        add("path_share", c.buyers/(s.users+1.f));
        add("co_conversion", c.to_msg/(c.co+.001f));

        add("v", s.views);
        add("f", s.fav);
        add("m", s.msg);
        add("u", s.users);
        add("v1h", s.v1);
        add("v6h", s.v6);
        add("v24h", s.v24);
        add("v7d", s.v7d);
        add("f24h", s.f24);
        add("f7d", s.f7d);
        add("m24h", s.m24);
        add("m7d", s.m7d);
        add("first_event", s.first);
        add("last_event", s.last);
        add("last_message", s.last_msg);
        add("last_favorite", s.last_fav);
        add("hot", s.popularity);
        add("conversion", (s.msg+.3f)/(s.users+10));
        add("conversion_day", (s.m24+.3f)/(s.v24+10));
        add("like_rate", (s.fav+1.f)/(s.users+10));
        add("repeat_rate", float(s.views)/(s.users+1));
        add("growth", (s.v24+1.f)/(s.v7d+7));
        add("velocity", (s.v6+1.f)/(s.v24+4));
        add("frequency", s.users/(s.first/86400.f+.3f));
        add("audience_ratio", (s.users+1.f)/(base.users+1));
        add("item_age_diff", abs(s.first-base.first));
        add("other_activity", a.last-s.last);
        add("exclusive", s.users == 1 && a.rank);
        add("other_views", s.views-a.n);
        add("other_favorites", s.fav-a.fav);
        add("category", items[i].category);
        add("v15m", s.v15);
        add("age_at_view", s.first-a.last);
        add("active_span", s.first-s.last);
        add("last_dwell", a.last_gap);
        add("max_dwell", a.max_gap);
        add("mean_dwell", a.dwell/float(max(1,a.n)));
        add("message_share", q.messages/float(q.size));
        add("fav_share", q.favorites/float(q.size));
        add("distinct_seeds", c.seeds);
        add("anchor_overlap", c.anchor_users);
        add("graph_age", c.age);
        add("recent_co", c.recent);
        add("adjacent", c.close);
        add("similarity", c.similarity);
        add("max_sim", c.max_sim);
        add("anchor_cosine", c.anchor_users/sqrtf((1.f+base.users)*(1.f+s.users)));
        add("first_msg_delta", s.first-s.last_msg);
        add("anchor_overlap_rate", c.anchor_users/(s.users+1.f));
        add("similar_activity", c.recent/(.001f+c.co));
        auto sim = r.embedding.similarities(i, q.anchor, q.seen);
        add("i2v_anchor", sim[0]);
        add("i2v_best", sim[1]);
        add("i2v_mean", sim[2]);
        add("trending_rank", c.fresh);
        add("trending", s.trending);
        add("personal_pool", q.visited);
        add("repeat_pool", q.repeated);
        add("favorite_pool", q.liked);
        add("session_size", q.last_session);
        add("messages_since", a.messages_since);
        add("favorites_since", a.favorites_since);
        add("previous_visit", a.previous-a.last);
        add("last_user_msg", q.last_message);
        add("last_user_fav", q.last_favorite);
        add("message_distance", a.last-q.last_message);
        add("recent_like", a.fav && a.last_fav == q.last_favorite);
        add("contact_after_view", a.rank && s.last_msg < a.last);
        add("relative_views", float(a.n)/(1+q.size-q.messages-q.favorites));
        add("recent_fraction", s.v1/(s.views+1.f));
        add("new_demand", (s.v6+2.f*s.f24+6.f*s.m24)/(1+s.first/3600.f));
        add("co_relative", c.recent/(1.f+s.users));
        fwrite(&row, sizeof(int)*5 + count*sizeof(float), 1, stdout);
    }
};
