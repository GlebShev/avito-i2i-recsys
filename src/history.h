#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std;

constexpr int DAY = 86400;
enum Action { VIEW, FAV, MESSAGE };

struct Item { int id, loc, category, region; };
struct Query { int group, user, anchor, is_public; };
struct Event {
    int user, item, packed;
    int type() const { return packed & 3; }
    int time() const { return (packed - type()) / 4; }
};
struct Range {
    int start, end;
    int size() const { return end - start; }
};

struct Group {
    vector<Item> items;
    vector<Event> events;
    vector<Range> histories;
    unordered_map<int, int> anchors;

    // Future messages are used only for labels. Neighbour searches end at the cutoff.
    void split(int cutoff) {
        sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
            return tie(a.user, a.packed, a.item) < tie(b.user, b.packed, b.item);
        });
        for (int l = 0, r; l < int(events.size()); l = r) {
            r = l + 1;
            while (r < int(events.size()) && events[r].user == events[l].user) ++r;
            int k = r;
            while (k > l && events[k-1].time() >= cutoff) --k;
            histories.push_back({l, k});
        }
    }
};

// The parquet reader produces one sorted run per input batch.
struct Dataset {
    ifstream catalog, history;
    vector<int> sizes;
    vector<vector<pair<int64_t, int>>> runs;
    vector<vector<Query>> queries;

    Dataset(const string& path, bool only_public):
        catalog(path + "/catalog.bin", ios::binary), history(path + "/history.bin", ios::binary) {
        ifstream meta(path + "/groups.txt");
        string line;
        vector<vector<int>> counts;
        while (getline(meta, line)) {
            istringstream in(line);
            int size;
            in >> size;
            sizes.push_back(size);
            counts.emplace_back();
            for (int n; in >> n;) counts.back().push_back(n);
        }
        runs.resize(sizes.size());
        int64_t offset = 0;
        for (int b = 0; b < int(counts.at(0).size()); ++b) {
            for (int g = 0; g < int(sizes.size()); ++g) {
                int n = counts[g][b];
                if (n) runs[g].push_back({offset, n});
                offset += n;
            }
        }
        queries.resize(sizes.size());
        ifstream input(path + "/queries.bin", ios::binary);
        Query q;
        while (input.read((char*)&q, sizeof(q)))
            if (!only_public || q.is_public) queries[q.group].push_back(q);
    }

    Group load(int g, int base, int cutoff) {
        Group d;
        d.items.resize(sizes[g]);
        catalog.seekg(base * sizeof(Item));
        catalog.read((char*)d.items.data(), sizes[g] * sizeof(Item));
        for (auto [offset, n] : runs[g]) {
            auto start = d.events.size();
            d.events.resize(start + n);
            history.seekg(offset * sizeof(Event));
            history.read((char*)&d.events[start], n * sizeof(Event));
        }
        for (auto& e : d.events) e.item -= base;
        if (!cutoff)
            for (auto q : queries[g]) d.anchors[q.user] = q.anchor - base;
        d.split(cutoff);
        return d;
    }
};
