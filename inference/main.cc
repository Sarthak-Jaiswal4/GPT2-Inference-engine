#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <regex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include <random>
#include "include/json.hpp"

using tensor=std::vector<float>;
using std::ifstream;
using std::map;
using std::pair;
using std::span;
using std::string;
using std::unordered_map;
using std::vector;

constexpr int NUM_LAYERS = 12;
constexpr int EMBEDDING_DIMENSION = 768;
constexpr int NUM_HEADS = 12;
constexpr int HEAD_DIM = EMBEDDING_DIMENSION / NUM_HEADS;
constexpr int MAX_SEQ_LEN = 1024;
constexpr float EPSILON = 1e-5f;
constexpr float PI = 3.14159265358979323846f;
std::mt19937 rng(std::random_device{}());

struct TransformerInput{
    // for attention
    tensor qWeights, kWeights, vWeights;
    tensor qBias, kBias, vBias;

    tensor oWeights, oBiases;

    // for MLP
    tensor l1Weights, l2Weights;
    tensor l1Biases, l2Biases;

    // for layer norm
    tensor lnAttnWeights, lnAttnBiases;
    tensor lnMlpWeights, lnMlpBiases;
};

struct weights{

    // embedding, position embedding
    tensor embeddingWeights, positionEmbeddingWeights;
    tensor embeddingBias, positionEmbeddingBias;

    // transformers
    vector<TransformerInput> transformerWeights;
    //after everything
    tensor finalBias, finalWeights;

    weights() : transformerWeights(12){

        //read from stream into a vector into the ram
        auto readFromFile= [] (tensor& vec, ifstream& stream, int maxCount=0){
            float input;
            if(maxCount>0){
                while(stream >> input){
                    vec.push_back(input);
                    if(vec.size() >= static_cast<size_t>(maxCount)) {
                        break;
                    }
                }
            }
            else{
                while(stream >> input){
                    vec.push_back(input);
                }
            }
        };

        auto load = [&](tensor& dest, const std::string& path) {
            ifstream file(path);
            if(!file){
                std::cerr<<"failed to open"<< path <<"\n";
                std::exit(1);
            }
            readFromFile(dest, file);
        };

        auto loadFusedQkv = [&](TransformerInput& layer, const std::string& prefix) {
            tensor attnWeight, attnBias;
            load(attnWeight, prefix + ".attn.c_attn.weight.txt");
            load(attnBias, prefix + ".attn.c_attn.bias.txt");

            const int nEmbd = 768;
            layer.qWeights.resize(nEmbd * nEmbd);
            layer.kWeights.resize(nEmbd * nEmbd);
            layer.vWeights.resize(nEmbd * nEmbd);
            for (int row = 0; row < nEmbd; ++row) {
                for (int col = 0; col < nEmbd; ++col) {
                    layer.qWeights[row * nEmbd + col] = attnWeight[row * (3 * nEmbd) + col];
                    layer.kWeights[row * nEmbd + col] = attnWeight[row * (3 * nEmbd) + nEmbd + col];
                    layer.vWeights[row * nEmbd + col] = attnWeight[row * (3 * nEmbd) + 2 * nEmbd + col];
                }
            }
            layer.qBias.assign(attnBias.begin(), attnBias.begin() + nEmbd);
            layer.kBias.assign(attnBias.begin() + nEmbd, attnBias.begin() + 2 * nEmbd);
            layer.vBias.assign(attnBias.begin() + 2 * nEmbd, attnBias.end());
        };

        load(embeddingWeights, "../weights/transformer.wte.weight.txt");
        load(positionEmbeddingWeights, "../weights/transformer.wpe.weight.txt");

        for(int i=0;i<12;i++){
            auto& layer = transformerWeights[i];
            std::string prefix = "../weights/transformer.h." + std::to_string(i);
            std::cerr << "loading layer " << i << "...\n";

            load(layer.lnAttnWeights, prefix + ".ln_1.weight.txt");
            load(layer.lnAttnBiases, prefix + ".ln_1.bias.txt");

            loadFusedQkv(layer, prefix);

            load(layer.oWeights, prefix + ".attn.c_proj.weight.txt");
            load(layer.oBiases, prefix + ".attn.c_proj.bias.txt");

            load(layer.lnMlpWeights, prefix + ".ln_2.weight.txt");
            load(layer.lnMlpBiases, prefix + ".ln_2.bias.txt");

            load(layer.l1Weights, prefix + ".mlp.c_fc.weight.txt");
            load(layer.l1Biases, prefix + ".mlp.c_fc.bias.txt");
            load(layer.l2Weights, prefix + ".mlp.c_proj.weight.txt");
            load(layer.l2Biases, prefix + ".mlp.c_proj.bias.txt");
        }

        load(finalWeights, "../weights/transformer.ln_f.weight.txt");
        load(finalBias, "../weights/transformer.ln_f.bias.txt");
        std::cerr << "weights loaded.\n";
    }

};

struct KVCache {
    tensor keys;
    tensor values;
};

float gelu(float x) {
    return 0.5f * x * (1 + std::tanh(std::sqrt(2 / PI) * (x + 0.044715f * std::pow(x, 3))));
}

vector<string> gpt2tokens;
unordered_map<string,int> gpt2tokentotokenid;
map<pair<string,string>,int> merges;

string byteToSymbol[256];
int codepointToByte[512];
vector<KVCache> cache(NUM_LAYERS);

void initKVCache() {
    const int layerCacheSize = NUM_HEADS * MAX_SEQ_LEN * HEAD_DIM;
    for (auto& layer : cache) {
        layer.keys.assign(layerCacheSize, 0.0f);
        layer.values.assign(layerCacheSize, 0.0f);
    }
}

void resetKVCache() {
    for (auto& layer : cache) {
        std::fill(layer.keys.begin(), layer.keys.end(), 0.0f);
        std::fill(layer.values.begin(), layer.values.end(), 0.0f);
    }
}

string encodeCodepoint(int cp) {
    string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

void initByteLevel() {
    for (int& byte : codepointToByte) byte = -1;

    vector<int> listed;
    for (int i = '!'; i <= '~'; i++) listed.push_back(i);
    for (int i = 0xA1; i <= 0xAC; i++) listed.push_back(i);
    for (int i = 0xAE; i <= 0xFF; i++) listed.push_back(i);

    vector<bool> present(256, false);
    for (int b : listed) present[b] = true;

    vector<int> bytes = listed;
    vector<int> codepoints = listed;
    int next = 0;
    for (int b = 0; b < 256; b++) {
        if (!present[b]) {
            bytes.push_back(b);
            codepoints.push_back(256 + next);
            next++;
        }
    }

    for (size_t i = 0; i < bytes.size(); i++) {
        byteToSymbol[bytes[i]] = encodeCodepoint(codepoints[i]);
        codepointToByte[codepoints[i]] = bytes[i];
    }
}

int nextCodepoint(const string& text, size_t& index) {
    unsigned char c = static_cast<unsigned char>(text[index]);
    if (c < 0x80) {
        index += 1;
        return c;
    }
    if ((c & 0xE0) == 0xC0) {
        int cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(text[index + 1]) & 0x3F);
        index += 2;
        return cp;
    }
    int cp = ((c & 0x0F) << 12)
        | ((static_cast<unsigned char>(text[index + 1]) & 0x3F) << 6)
        | (static_cast<unsigned char>(text[index + 2]) & 0x3F);
    index += 3;
    return cp;
}

string decodeToken(const string& token) {
    string bytes;
    size_t index = 0;
    while (index < token.size()) {
        int cp = nextCodepoint(token, index);
        int byte = cp >= 0 && cp < 512 ? codepointToByte[cp] : -1;
        if (byte < 0) return token;
        bytes.push_back(static_cast<char>(byte));
    }
    return bytes;
}

string gettokenfromTokenId(int tokenid){
    return decodeToken(gpt2tokens[tokenid]);
}

vector<string> pretokens(const string& text) {
    // std::regex has no \p{L} or \p{N}, so letters and digits are the ASCII classes.
    static const std::regex pattern(
        R"('s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^ \t\r\n\f\vA-Za-z0-9]+|[ \t\r\n\f\v]+(?![^ \t\r\n\f\v])|[ \t\r\n\f\v]+)");
    vector<string> parts;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), pattern); it != std::sregex_iterator(); ++it) {
        parts.push_back(it->str());
    }
    return parts;
}

vector<int> bpe(const string& piece) {
    vector<string> symbols;
    symbols.reserve(piece.size());
    for (unsigned char byte : piece) symbols.push_back(byteToSymbol[byte]);

    while (symbols.size() > 1) {
        int bestRank = std::numeric_limits<int>::max();
        int bestIndex = -1;
        for (int i = 0; i + 1 < static_cast<int>(symbols.size()); i++) {
            auto found = merges.find({symbols[i], symbols[i + 1]});
            if (found != merges.end() && found->second < bestRank) {
                bestRank = found->second;
                bestIndex = i;
            }
        }
        if (bestIndex < 0) break;
        symbols[bestIndex] += symbols[bestIndex + 1];
        symbols.erase(symbols.begin() + bestIndex + 1);
    }

    vector<int> ids;
    ids.reserve(symbols.size());
    for (const string& symbol : symbols) {
        auto found = gpt2tokentotokenid.find(symbol);
        if (found == gpt2tokentotokenid.end()) {
            std::cerr << "token missing from vocab\n";
            std::exit(1);
        }
        ids.push_back(found->second);
    }
    return ids;
}

vector<int> tokenize(const string& text) {
    vector<int> ids;
    for (const string& piece : pretokens(text)) {
        auto pieceIds = bpe(piece);
        ids.insert(ids.end(), pieceIds.begin(), pieceIds.end());
    }
    return ids;
}

void parseMerges(const nlohmann::json& mergeList) {
    int rank = 0;
    for (const auto& merge : mergeList) {
        merges[{merge[0].get<string>(), merge[1].get<string>()}] = rank++;
    }
}

void loadvocab() {
    initByteLevel();
    using json = nlohmann::json;
    std::ifstream f("../weights/tokenizer/tokenizer.json");
    if (!f) {
        std::cerr << "failed to open ../weights/tokenizer/tokenizer.json\n";
        std::exit(1);
    }

    const json data = json::parse(f);
    const auto& vocab = data["model"]["vocab"];
    gpt2tokens.assign(vocab.size(), "");
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        int id = it.value().get<int>();
        if (id >= static_cast<int>(gpt2tokens.size())) gpt2tokens.resize(id + 1);
        gpt2tokens[id] = it.key();
        gpt2tokentotokenid[it.key()] = id;
    }
    parseMerges(data["model"]["merges"]);
    std::cerr << "vocab loaded: " << gpt2tokens.size() << " tokens\n";
}

tensor addVectors(std::span<const float> a, std::span<const float> b) {
    assert(a.size() == b.size());
    tensor result(a.begin(), a.end());
    for (size_t i = 0; i < a.size(); i++)
      result[i] += b[i];
    return result;
}

tensor matMul(span<const float> a, int an, int am, span<const float> b, int bn, int bm) {
    assert(am == bn);

    constexpr int BI = 32;
    constexpr int BK = 64;
    constexpr int BJ = 64;

    vector<float> result(an * bm, 0.0f);

    for (int ii = 0; ii < an; ii += BI) {
        const int iEnd = std::min(ii + BI, an);
        for (int kk = 0; kk < bn; kk += BK) {
            const int kEnd = std::min(kk + BK, bn);
            for (int jj = 0; jj < bm; jj += BJ) {
                const int jEnd = std::min(jj + BJ, bm);

                for (int i = ii; i < iEnd; i++) {
                    float* cRow = result.data() + i * bm;
                    const float* aRow = a.data() + i * am;
                    for (int k = kk; k < kEnd; k++) {
                        const float a_ik = aRow[k];
                        const float* bRow = b.data() + k * bm;
                        for (int j = jj; j < jEnd; j++) {
                            cRow[j] += a_ik * bRow[j];
                        }
                    }
                }
            }
        }
    }
    return result;
}

tensor transpose(span<const float> a,int n,int m){
    vector<float> result(n*m);
    for(int i=0;i<m;i++){
        for(int j=0;j<n;j++){
            result[i*n+j]=a[j*m+i];
        }
    }
    return result;
}

float dotproduct(span<const float> a,span<const float> b){
    float result=0;
    for(size_t i=0;i<a.size();i++){
        result+=a[i]*b[i];
    }
    return result;
}

tensor layerNorm(span<const float> ogEmbeddings,span<const float> weights,span<const float> bias) {
    float mean=0,variance=0;
    int n=ogEmbeddings.size();

    for(auto &i: ogEmbeddings)  mean+=i;
    mean /=n;

    for(auto &i:ogEmbeddings)   variance+=(i-mean)*(i-mean);
    variance /=n;

    float modifiedStandardDeviation=std::sqrt(variance+EPSILON);

    tensor output(n);
    for(int i=0;i<n;i++){
        float normalizedValue=(ogEmbeddings[i]-mean)/modifiedStandardDeviation;
        output[i]=normalizedValue*weights[i]+bias[i];
    }
    return output;
}

tensor forwardPass(span<const float> weights, span<const float> bias, span<const float> inputs, bool applyGelu = false) {
    const int nIn = static_cast<int>(inputs.size());
    const int nOut = static_cast<int>(bias.size());
    tensor output(bias.begin(), bias.end());

    constexpr int BJ = 64;
    for (int jj = 0; jj < nOut; jj += BJ) {
        const int jEnd = std::min(jj + BJ, nOut);
        for (int in = 0; in < nIn; in++) {
            const float x = inputs[in];
            const float* weightRow = weights.data() + in * nOut;
            for (int out = jj; out < jEnd; out++) {
                output[out] += x * weightRow[out];
            }
        }
    }

    if (applyGelu) {
        for (int out = 0; out < nOut; out++) {
            output[out] = gelu(output[out]);
        }
    }
    return output;
}

tensor softmax(span<const float> input){
    int n=input.size();
    float mx=*std::max_element(input.begin(),input.end());

    tensor output(n);

    for(int i=0;i<n;i++){
        output[i]=std::exp(input[i]-mx);
    }

    float sum=std::accumulate(output.begin(),output.end(),0.0f);

    for(auto &i:output){
        i/=sum;
    }
    return output;
}

tensor attention(span<const float> embeddings, int numTokens, int startPos, int embedDim, int headDim, int layerIndex, int head, span<const float> qWeights, span<const float> kWeights, span<const float> vWeights, span<const float> qBias, span<const float> kBias, span<const float> vBias, bool useCache = true) {

    const int totalTokens = startPos + numTokens;
    assert(totalTokens <= MAX_SEQ_LEN);
    assert(useCache || startPos == 0);

    tensor qProjections(numTokens * headDim);
    tensor localKeys, localValues;
    if (!useCache) {
        localKeys.resize(numTokens * headDim);
        localValues.resize(numTokens * headDim);
    }

    for (int t = 0; t < numTokens; t++) {
        auto tokenEmb = embeddings.subspan(t * embedDim, embedDim);
        const int pos = startPos + t;
        const int headBase = head * headDim;

        float* qOut = qProjections.data() + t * headDim;
        float* kOut = useCache
            ? (cache[layerIndex].keys.data() + (head * MAX_SEQ_LEN + pos) * headDim)
            : (localKeys.data() + t * headDim);
        float* vOut = useCache
            ? (cache[layerIndex].values.data() + (head * MAX_SEQ_LEN + pos) * headDim)
            : (localValues.data() + t * headDim);

        for (int d = 0; d < headDim; d++) {
            qOut[d] = qBias[headBase + d];
            kOut[d] = kBias[headBase + d];
            vOut[d] = vBias[headBase + d];
        }

        for (int in = 0; in < embedDim; in++) {
            const float x = tokenEmb[in];
            const float* qRow = qWeights.data() + in * embedDim + headBase;
            const float* kRow = kWeights.data() + in * embedDim + headBase;
            const float* vRow = vWeights.data() + in * embedDim + headBase;
            for (int d = 0; d < headDim; d++) {
                qOut[d] += x * qRow[d];
                kOut[d] += x * kRow[d];
                vOut[d] += x * vRow[d];
            }
        }
    }

    const int headOffset = head * MAX_SEQ_LEN * headDim;
    span<const float> cachedKeys = useCache
        ? span<const float>(cache[layerIndex].keys.data() + headOffset, totalTokens * headDim)
        : span<const float>(localKeys);
    span<const float> cachedValues = useCache
        ? span<const float>(cache[layerIndex].values.data() + headOffset, totalTokens * headDim)
        : span<const float>(localValues);

    tensor scores(numTokens * totalTokens);
    const float scale = std::sqrt(static_cast<float>(headDim));

    for (int i = 0; i < numTokens; i++) {
        auto qRow = span<const float>(qProjections).subspan(i * headDim, headDim);
        const int qPos = startPos + i;
        for (int j = 0; j <= qPos; j++) {
            auto kRow = cachedKeys.subspan(j * headDim, headDim);
            scores[i * totalTokens + j] = dotproduct(qRow, kRow) / scale;
        }
        for (int j = qPos + 1; j < totalTokens; j++) {
            scores[i * totalTokens + j] = -std::numeric_limits<float>::infinity();
        }
    }

    for (int i = 0; i < numTokens; i++) {
        auto row = span<const float>(scores).subspan(i * totalTokens, totalTokens);
        auto softrow = softmax(row);
        for (int j = 0; j < totalTokens; j++)
            scores[i * totalTokens + j] = softrow[j];
    }

    return matMul(scores, numTokens, totalTokens, cachedValues, totalTokens, headDim);
}

tensor multiHeadAttention(int numTokens, int startPos, int embedDim, int heads, int headDim, int layerIndex,
    std::span<const float> embeddings, std::span<const float> qWeights,
    std::span<const float> kWeights, std::span<const float> vWeights,
    std::span<const float> qBiases, std::span<const float> kBiases,
    std::span<const float> vBiases, std::span<const float> oWeights,
    std::span<const float> oBiases, bool useCache = true) {
    
    tensor concat(numTokens * embedDim, 0.0f);

    for (int h = 0; h < heads; h++) {
        auto headOut = attention(embeddings, numTokens, startPos, embedDim, headDim, layerIndex, h, qWeights, kWeights, vWeights, qBiases, kBiases, vBiases, useCache);
        for (int i = 0; i < numTokens; i++)
            for (int j = 0; j < headDim; j++)
                concat[i * embedDim + h * headDim + j] = headOut[i * headDim + j];
    }

    // oWeights is HF Conv1D (embedDim, embedDim) = (in, out)
    auto projected = matMul(concat, numTokens, embedDim, oWeights, embedDim, embedDim);
    for (int i = 0; i < numTokens; i++)
        for (int j = 0; j < embedDim; j++)
            projected[i * embedDim + j] += oBiases[j];

    return projected;
}

tensor mlp(int numTokens, int dimension, span<const float> embeddings, span<const float> l1weights, span<const float> l1bias, span<const float> l2weights, span<const float> l2bias) {
    if (numTokens == 1) {
        auto hiddenOut = forwardPass(l1weights, l1bias, embeddings, true);
        return forwardPass(l2weights, l2bias, hiddenOut);
    }

    const int hiddenDim = static_cast<int>(l1bias.size());
    tensor hidden = matMul(embeddings, numTokens, dimension, l1weights, dimension, hiddenDim);
    for (int i = 0; i < numTokens; i++) {
        float* row = hidden.data() + i * hiddenDim;
        for (int j = 0; j < hiddenDim; j++) {
            row[j] = gelu(row[j] + l1bias[j]);
        }
    }

    tensor result = matMul(hidden, numTokens, hiddenDim, l2weights, hiddenDim, dimension);
    for (int i = 0; i < numTokens; i++) {
        float* row = result.data() + i * dimension;
        for (int j = 0; j < dimension; j++) {
            row[j] += l2bias[j];
        }
    }
    return result;
}

tensor transformer(const TransformerInput &input, int layerIndex, int numTokens, int startPos, const tensor &embeddings, bool useCache = true) {
    tensor normedAttn(numTokens * EMBEDDING_DIMENSION);
    for (int i = 0; i < numTokens; i++) {
        auto tokenEmbedding =std::span<const float>(embeddings).subspan(i * EMBEDDING_DIMENSION, EMBEDDING_DIMENSION);
        auto normed =layerNorm(tokenEmbedding, input.lnAttnWeights, input.lnAttnBiases);
        for (int j = 0; j < EMBEDDING_DIMENSION; j++)
            normedAttn[i * EMBEDDING_DIMENSION + j] = normed[j];
    }

    auto attentionResult = multiHeadAttention(
    numTokens, startPos, EMBEDDING_DIMENSION, NUM_HEADS, HEAD_DIM, layerIndex, normedAttn,
    input.qWeights, input.kWeights, input.vWeights, input.qBias,
    input.kBias, input.vBias, input.oWeights, input.oBiases, useCache);

    tensor residual1 = addVectors(embeddings, attentionResult);

    tensor normedMlp(numTokens * EMBEDDING_DIMENSION);
    for (int i = 0; i < numTokens; i++) {
        auto token = std::span<const float>(residual1).subspan(i * EMBEDDING_DIMENSION, EMBEDDING_DIMENSION);
        auto normed = layerNorm(token, input.lnMlpWeights, input.lnMlpBiases);
        for (int j = 0; j < EMBEDDING_DIMENSION; j++)
            normedMlp[i * EMBEDDING_DIMENSION + j] = normed[j];
    }

    auto mlpResult =mlp(numTokens, EMBEDDING_DIMENSION, normedMlp, input.l1Weights,input.l1Biases, input.l2Weights, input.l2Biases);

    return addVectors(residual1, mlpResult);
}

tensor GPT(const weights &model, int numTokens, int startPos, const tensor &embeddings, bool useCache = true){
    tensor hidden = embeddings;
    for (int layerIdx = 0; layerIdx < static_cast<int>(model.transformerWeights.size()); layerIdx++) {
        hidden = transformer(model.transformerWeights[layerIdx], layerIdx, numTokens, startPos, hidden, useCache);
    }

    auto last = span<const float>(hidden).subspan((numTokens - 1) * EMBEDDING_DIMENSION, EMBEDDING_DIMENSION);
    auto normed = layerNorm(last, model.finalWeights, model.finalBias);

    const int vocab = model.embeddingWeights.size() / EMBEDDING_DIMENSION;
    tensor logits(vocab);
    for (int token = 0; token < vocab; token++) {
        float sum = 0;
        for (int dim = 0; dim < EMBEDDING_DIMENSION; dim++) {
            sum += normed[dim] * model.embeddingWeights[token * EMBEDDING_DIMENSION + dim];
        }
        logits[token] = sum;
    }

    return logits;
}

tensor getTokenEmbeddings(const weights& model, span<const int> tokenIds, int startPos) {
    const int numTokens = static_cast<int>(tokenIds.size());
    assert(startPos + numTokens <= MAX_SEQ_LEN);
    tensor embeddings(numTokens * EMBEDDING_DIMENSION);
    for (int t = 0; t < numTokens; t++) {
        const float* token = &model.embeddingWeights[tokenIds[t] * EMBEDDING_DIMENSION];
        const float* position = &model.positionEmbeddingWeights[(startPos + t) * EMBEDDING_DIMENSION];
        for (int dim = 0; dim < EMBEDDING_DIMENSION; dim++) {
            embeddings[t * EMBEDDING_DIMENSION + dim] = token[dim] + position[dim];
        }
    }
    return embeddings;
}

int topKSampling(const tensor& logits,int k,float temperature) {
    if (temperature <= 0.0f)
        throw std::invalid_argument("Temperature must be positive");

    int vocabSize = logits.size();

    if (k <= 0 || k > vocabSize)
        throw std::invalid_argument("Invalid K");

    // Step 1: Apply temperature
    tensor scaledLogits = logits;

    for (float& x : scaledLogits)
        x /= temperature;

    // Step 2: Find indices of the K largest logits
    vector<int> indices(vocabSize);

    for (int i = 0; i < vocabSize; i++)
        indices[i] = i;

    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(), [&](int a, int b) {
        return scaledLogits[a] > scaledLogits[b];
    });

    // Step 3: Extract only the Top-K logits
    tensor topKLogits(k);

    for (int i = 0; i < k; i++)
        topKLogits[i] = scaledLogits[indices[i]];

    // Step 4: Apply softmax to Top-K logits
    tensor probs = softmax(topKLogits);

    // Step 5: Sample from the probability distribution
    std::discrete_distribution<int> dist(probs.begin(), probs.end());

    int selectedIndex = dist(rng);

    // Return the original vocabulary token ID
    return indices[selectedIndex];
}

#include "include/tests.hpp"
#include "include/benchmark.hpp"

int main(int argc, char** argv) {
    loadvocab();
    weights model;
    initKVCache();

    if (argc > 1 && string(argv[1]) == "--test") {
        return runKVCacheEquivalenceTests(model) ? 0 : 1;
    }
    if (argc > 1 && string(argv[1]) == "--bench") {
        runBenchmark(model);
        return 0;
    }

    std::cout << "type a query, then the token limit. Example: hello 200\n";
    std::cout << "press Enter on an empty line to stop.\n";

    const int eos = gpt2tokentotokenid["<|endoftext|>"];
    string line;
    while (true) {
        std::cout << "> " << std::flush;
        if (!std::getline(std::cin, line)) break;

        size_t split = line.find_last_of(" \t");
        if (split == string::npos || split == 0) {
            if (line.empty()) break;
            std::cerr << "write the query, then the token limit: hello 200\n";
            continue;
        }

        string prompt = line.substr(0, split);
        while (!prompt.empty() && (prompt.back() == ' ' || prompt.back() == '\t')) prompt.pop_back();
        string limitText = line.substr(split + 1);
        bool numeric = !limitText.empty() && std::all_of(limitText.begin(), limitText.end(), [](char c) {
            return c >= '0' && c <= '9';
        });
        if (prompt.empty() || !numeric) {
            std::cerr << "write the query, then the token limit: hello 200\n";
            continue;
        }
        int newTokens = std::atoi(limitText.c_str());
        if (newTokens <= 0) {
            std::cerr << "token limit must be greater than 0\n";
            continue;
        }

        vector<int> tokens = tokenize(prompt);
        if (tokens.empty()) {
            std::cerr << "prompt produced no tokens\n";
            continue;
        }
        if (static_cast<int>(tokens.size()) >= MAX_SEQ_LEN) {
            std::cerr << "prompt exceeds max context length (" << MAX_SEQ_LEN << ")\n";
            continue;
        }

        resetKVCache();
        std::cout << prompt;

        using Clock = std::chrono::steady_clock;
        auto genStart = Clock::now();

        // Prefill: process the entire prompt in one pass to populate KV cache
        int promptLen = static_cast<int>(tokens.size());
        tensor embeddings = getTokenEmbeddings(model, tokens, 0);
        tensor logits = GPT(model, promptLen, 0, embeddings);
        int next = topKSampling(logits, 50, 0.8f);
        tokens.push_back(next);
        int generatedTokens = 1;
        int decodeTokens = 0;

        auto decodeStart = Clock::now();
        if (next != eos) {
            std::cout << gettokenfromTokenId(next) << std::flush;

            // Decode: process one newly generated token at a time using cached K/V
            for (int step = 1; step < newTokens; step++) {
                if (static_cast<int>(tokens.size()) >= MAX_SEQ_LEN) break;
                int startPos = static_cast<int>(tokens.size()) - 1;
                tensor stepEmb = getTokenEmbeddings(model, span<const int>(&next, 1), startPos);
                tensor stepLogits = GPT(model, 1, startPos, stepEmb);
                next = topKSampling(stepLogits, 50, 0.8f);
                tokens.push_back(next);
                generatedTokens++;
                decodeTokens++;
                if (next == eos) break;
                std::cout << gettokenfromTokenId(next) << std::flush;
            }
        }
        auto genEnd = Clock::now();

        double prefillSec = std::chrono::duration<double>(decodeStart - genStart).count();
        double totalSec = std::chrono::duration<double>(genEnd - genStart).count();
        double decodeSec = std::chrono::duration<double>(genEnd - decodeStart).count();
        double totalTokPerSec = totalSec > 0.0 ? generatedTokens / totalSec : 0.0;
        std::cout << "\n[prefill: " << std::fixed << std::setprecision(2) << prefillSec
                  << "s (" << promptLen << " tok)";
        if (decodeTokens > 0 && decodeSec > 0.0) {
            std::cout << " | decode: " << (decodeTokens / decodeSec) << " tok/s ("
                      << decodeTokens << " tok in " << decodeSec << "s)";
        }
        std::cout << " | total: " << totalTokPerSec << " tok/s]\n";
    }
}