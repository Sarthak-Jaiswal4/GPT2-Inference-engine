#pragma once

#include <algorithm>
#include <cassert>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <span>
#include <string>
#include <vector>

inline void runBenchmark(const weights& model,
                         const std::string& prompt = "The quick brown fox jumps over the lazy dog",
                         int numNewTokens = 20) {
    using Clock = std::chrono::steady_clock;
    std::vector<int> baseTokens = tokenize(prompt);
    int promptLen = static_cast<int>(baseTokens.size());
    assert(promptLen > 0 && promptLen + numNewTokens < MAX_SEQ_LEN);

    auto argmax = [](const tensor& logits) {
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    };

    // 1. Before KV caching (full sequence recomputed every step)
    std::vector<int> uncachedTokens = baseTokens;
    auto t0 = Clock::now();
    tensor firstLogits = GPT(model, promptLen, 0, getTokenEmbeddings(model, uncachedTokens, 0), false);
    int next = argmax(firstLogits);
    uncachedTokens.push_back(next);
    auto tPrefillUncached = Clock::now();

    for (int step = 1; step < numNewTokens; step++) {
        tensor emb = getTokenEmbeddings(model, uncachedTokens, 0);
        tensor stepLogits = GPT(model, static_cast<int>(uncachedTokens.size()), 0, emb, false);
        next = argmax(stepLogits);
        uncachedTokens.push_back(next);
    }
    auto tEndUncached = Clock::now();

    // 2. After KV caching (prefill once, then incremental 1-token decode)
    resetKVCache();
    std::vector<int> cachedTokens = baseTokens;
    auto c0 = Clock::now();
    tensor cachedFirstLogits = GPT(model, promptLen, 0, getTokenEmbeddings(model, cachedTokens, 0), true);
    int cNext = argmax(cachedFirstLogits);
    cachedTokens.push_back(cNext);
    auto cPrefill = Clock::now();

    for (int step = 1; step < numNewTokens; step++) {
        int startPos = static_cast<int>(cachedTokens.size()) - 1;
        tensor stepEmb = getTokenEmbeddings(model, std::span<const int>(&cNext, 1), startPos);
        tensor stepLogits = GPT(model, 1, startPos, stepEmb, true);
        cNext = argmax(stepLogits);
        cachedTokens.push_back(cNext);
    }
    auto cEnd = Clock::now();

    assert(uncachedTokens == cachedTokens);

    double uncachedPrefillSec = std::chrono::duration<double>(tPrefillUncached - t0).count();
    double uncachedDecodeSec = std::chrono::duration<double>(tEndUncached - tPrefillUncached).count();
    double uncachedTotalSec = std::chrono::duration<double>(tEndUncached - t0).count();

    double cachedPrefillSec = std::chrono::duration<double>(cPrefill - c0).count();
    double cachedDecodeSec = std::chrono::duration<double>(cEnd - cPrefill).count();
    double cachedTotalSec = std::chrono::duration<double>(cEnd - c0).count();

    int decodeSteps = numNewTokens - 1;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\n=== Benchmark (prompt=" << promptLen << " tokens, generated=" << numNewTokens << " tokens) ===\n";
    std::cout << "Before KV cache:\n"
              << "  Prefill latency : " << uncachedPrefillSec * 1000.0 << " ms (" << (promptLen / uncachedPrefillSec) << " tok/s)\n"
              << "  Decode speed    : " << (decodeSteps / uncachedDecodeSec) << " tok/s (" << (uncachedDecodeSec * 1000.0 / decodeSteps) << " ms/tok)\n"
              << "  Overall         : " << (numNewTokens / uncachedTotalSec) << " tok/s (" << uncachedTotalSec << " s total)\n";
    std::cout << "After KV cache:\n"
              << "  Prefill latency : " << cachedPrefillSec * 1000.0 << " ms (" << (promptLen / cachedPrefillSec) << " tok/s)\n"
              << "  Decode speed    : " << (decodeSteps / cachedDecodeSec) << " tok/s (" << (cachedDecodeSec * 1000.0 / decodeSteps) << " ms/tok)\n"
              << "  Overall         : " << (numNewTokens / cachedTotalSec) << " tok/s (" << cachedTotalSec << " s total)\n";
    std::cout << "Speedup (decode)  : " << ((decodeSteps / cachedDecodeSec) / (decodeSteps / uncachedDecodeSec)) << "x\n";
    std::cout << "Speedup (overall) : " << ((numNewTokens / cachedTotalSec) / (numNewTokens / uncachedTotalSec)) << "x\n";
}
