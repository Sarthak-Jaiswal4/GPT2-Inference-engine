#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <span>
#include <string>
#include <vector>

struct LogitDiffStats {
    float maxAbsDiff = 0.0f;
    int maxDiffIndex = -1;
    int argmaxA = -1;
    int argmaxB = -1;
    bool passed = false;
};

inline LogitDiffStats compareLogits(const tensor& a, const tensor& b, float tolerance) {
    assert(a.size() == b.size());
    LogitDiffStats stats;
    for (size_t i = 0; i < a.size(); i++) {
        float diff = std::abs(a[i] - b[i]);
        if (diff >= stats.maxAbsDiff) {
            stats.maxAbsDiff = diff;
            stats.maxDiffIndex = static_cast<int>(i);
        }
    }
    stats.argmaxA = static_cast<int>(std::max_element(a.begin(), a.end()) - a.begin());
    stats.argmaxB = static_cast<int>(std::max_element(b.begin(), b.end()) - b.begin());
    stats.passed = (stats.maxAbsDiff < tolerance) && (stats.argmaxA == stats.argmaxB);
    return stats;
}

inline bool runKVCacheEquivalenceTests(const weights& model) {
    constexpr float TOLERANCE = 1e-4f;
    bool allPassed = true;

    // Test 1: Prefill equivalence
    {
        const std::string prompt = "Once upon a time";
        std::vector<int> promptTokens = tokenize(prompt);
        tensor emb = getTokenEmbeddings(model, promptTokens, 0);

        tensor logitsOriginal = GPT(model, static_cast<int>(promptTokens.size()), 0, emb, false);

        resetKVCache();
        tensor logitsCached = GPT(model, static_cast<int>(promptTokens.size()), 0, emb, true);

        auto stats = compareLogits(logitsOriginal, logitsCached, TOLERANCE);
        std::cout << "[Test 1 - Prefill equivalence] tokens=" << promptTokens.size()
                  << " maxAbsDiff=" << std::scientific << stats.maxAbsDiff
                  << " argmaxOrig=" << stats.argmaxA << " (\"" << gettokenfromTokenId(stats.argmaxA) << "\")"
                  << " argmaxCached=" << stats.argmaxB << " (\"" << gettokenfromTokenId(stats.argmaxB) << "\")"
                  << " -> " << (stats.passed ? "PASS" : "FAIL") << "\n";
        if (!stats.passed) allPassed = false;
    }

    // Test 2: Decode equivalence ([A, B, C] prefill + D decode at position 3 vs [A, B, C, D] from scratch)
    {
        std::vector<int> prefix = tokenize("Once upon a");
        assert(prefix.size() == 3);

        resetKVCache();
        tensor prefixEmb = getTokenEmbeddings(model, prefix, 0);
        tensor prefixLogits = GPT(model, static_cast<int>(prefix.size()), 0, prefixEmb, true);
        int tokenD = static_cast<int>(std::max_element(prefixLogits.begin(), prefixLogits.end()) - prefixLogits.begin());

        // Incremental decode of D at position 3 using the KV cache populated by [A, B, C]
        tensor stepEmb = getTokenEmbeddings(model, std::span<const int>(&tokenD, 1), 3);
        tensor logitsIncremental = GPT(model, 1, 3, stepEmb, true);

        // Full uncached pass on [A, B, C, D] from scratch
        std::vector<int> fullSeq = prefix;
        fullSeq.push_back(tokenD);
        tensor fullEmb = getTokenEmbeddings(model, fullSeq, 0);
        tensor logitsFull = GPT(model, static_cast<int>(fullSeq.size()), 0, fullEmb, false);

        auto stats = compareLogits(logitsFull, logitsIncremental, TOLERANCE);
        std::cout << "[Test 2 - Decode equivalence] D=" << tokenD << " (\"" << gettokenfromTokenId(tokenD) << "\")"
                  << " maxAbsDiff=" << std::scientific << stats.maxAbsDiff
                  << " argmaxFull=" << stats.argmaxA << " (\"" << gettokenfromTokenId(stats.argmaxA) << "\")"
                  << " argmaxInc=" << stats.argmaxB << " (\"" << gettokenfromTokenId(stats.argmaxB) << "\")"
                  << " -> " << (stats.passed ? "PASS" : "FAIL") << "\n";
        if (!stats.passed) allPassed = false;
    }

    return allPassed;
}
