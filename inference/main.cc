#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <regex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include "include/json.hpp"

using tensor=std::vector<float>;
using std::ifstream;
using std::map;
using std::pair;
using std::span;
using std::string;
using std::unordered_map;
using std::vector;

constexpr int EMBEDDING_DIMENSION = 768;
constexpr int NUM_HEADS = 12;
constexpr int HEAD_DIM = EMBEDDING_DIMENSION / NUM_HEADS;
constexpr float EPSILON = 1e-5f;
constexpr float PI = 3.14159265358979323846f;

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
                    if(vec.size() >= maxCount) {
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


float gelu(float x) {
    return 0.5f * x * (1 + std::tanh(std::sqrt(2 / PI) * (x + 0.044715f * std::pow(x, 3))));
}

vector<string> gpt2tokens;
unordered_map<string,int> gpt2tokentotokenid;
map<pair<string,string>,int> merges;

string byteToSymbol[256];
int codepointToByte[512];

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

tensor matMul(span<const float> a,int an,int am,span<const float> b,int bn,int bm){ 
    assert(am==bn);

    vector<float> result(an*bm,0);

    for(int i=0;i<an;i++){
        for(int j=0;j<bm;j++){
            for(int k=0;k<bn;k++){
                result[i*bm+j]+=a[i*am+k]*b[k*bm+j];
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

tensor forwardPass(span<const float> weights,span<const float> bias,span<const float> inputs,bool applyGelu=false){
    int nIn=inputs.size();
    int nOut=bias.size();
    tensor output(bias.begin(),bias.end());

    for(int out=0;out<nOut;out++){
        for(int in=0;in<nIn;in++){
            output[out]+=inputs[in]*weights[in*nOut+out];
        }

        if(applyGelu){
            output[out]=gelu(output[out]);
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

tensor attention(span<const float> embeddings,int numTokens,int embedDim,int headDim,int head,span<const float> qWeights,span<const float> kWeights,span<const float> vWeights,span<const float> qBias,span<const float> kBias,span<const float> vBias) {

    tensor qProjections(numTokens*headDim);
    tensor kProjections(numTokens*headDim);
    tensor vProjections(numTokens*headDim);

    for(int t=0;t<numTokens;t++){
        auto tokenEmb=embeddings.subspan(t*embedDim,embedDim);

        for(int d=0;d<headDim;d++){
            int out=head*headDim+d;
            float qValue=qBias[out];
            float kValue=kBias[out];
            float vValue=vBias[out];
            for(int in=0;in<embedDim;in++){
                qValue+=tokenEmb[in]*qWeights[in*embedDim+out];
                kValue+=tokenEmb[in]*kWeights[in*embedDim+out];
                vValue+=tokenEmb[in]*vWeights[in*embedDim+out];
            }
            qProjections[t*headDim+d]=qValue;
            kProjections[t*headDim+d]=kValue;
            vProjections[t*headDim+d]=vValue;
        }
    }

    auto kTranspose=transpose(kProjections,numTokens,headDim);
    auto scores=matMul(qProjections,numTokens,headDim,kTranspose,headDim,numTokens);

    float scale=std::sqrt(static_cast<float>(headDim));
    for(auto &i:scores) i/=scale;

    for(int i=0;i<numTokens;i++){
        for(int j=i+1;j<numTokens;j++){
            scores[i*numTokens+j]=-std::numeric_limits<float>::infinity();
        }
    }

    for (int i = 0; i < numTokens; i++) {
        auto row = span<const float>(scores).subspan(i * numTokens, numTokens);
        auto softrow = softmax(row);
        for (int j = 0; j < numTokens; j++)
            scores[i * numTokens + j] = softrow[j];
    }

    return matMul(scores, numTokens, numTokens, vProjections, numTokens, headDim);
}

tensor multiHeadAttention( int numTokens, int embedDim, int heads, int headDim,
    std::span<const float> embeddings, std::span<const float> qWeights,
    std::span<const float> kWeights, std::span<const float> vWeights,
    std::span<const float> qBiases, std::span<const float> kBiases,
    std::span<const float> vBiases, std::span<const float> oWeights,
    std::span<const float> oBiases) {
    
    tensor concat(numTokens * embedDim, 0.0f);

    for (int h = 0; h < heads; h++) {
        auto headOut =attention(embeddings, numTokens, embedDim, headDim, h, qWeights, kWeights, vWeights, qBiases, kBiases, vBiases);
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

tensor mlp(int numTokens,int dimension,span<const float> embeddings,span<const float> l1weights,span<const float> l1bias,span<const float> l2weights,span<const float> l2bias){
    tensor result(numTokens*dimension);

    for(int i=0;i<numTokens;i++){
        auto tokenEmb=embeddings.subspan(i*dimension,dimension);
        auto hiddenOut=forwardPass(l1weights,l1bias,tokenEmb,true);
        auto out=forwardPass(l2weights,l2bias,hiddenOut);

        for(int j=0;j<dimension;j++){
            result[i*dimension+j]=out[j];
        }
    }
    return result;
}

tensor transformer(const TransformerInput &input, int numTokens,const tensor &embeddings) {
    tensor normedAttn(numTokens * EMBEDDING_DIMENSION);
    for (int i = 0; i < numTokens; i++) {
        auto tokenEmbedding =std::span<const float>(embeddings).subspan(i * EMBEDDING_DIMENSION, EMBEDDING_DIMENSION);
        auto normed =layerNorm(tokenEmbedding, input.lnAttnWeights, input.lnAttnBiases);
        for (int j = 0; j < EMBEDDING_DIMENSION; j++)
            normedAttn[i * EMBEDDING_DIMENSION + j] = normed[j];
    }

    auto attentionResult = multiHeadAttention(
    numTokens, EMBEDDING_DIMENSION, NUM_HEADS, HEAD_DIM, normedAttn,
    input.qWeights, input.kWeights, input.vWeights, input.qBias,
    input.kBias, input.vBias, input.oWeights, input.oBiases);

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

int GPT(const weights &model, int numTokens, const tensor &embeddings){
    tensor hidden = embeddings;
    for (const auto &layer : model.transformerWeights) {
        hidden = transformer(layer, numTokens, hidden);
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

    auto probs = softmax(logits);
    return std::max_element(probs.begin(), probs.end()) - probs.begin();
}

tensor getTokenEmbeddings(const weights& model, const vector<int>& tokenIds) {
    const int numTokens = tokenIds.size();
    tensor embeddings(numTokens * EMBEDDING_DIMENSION);
    for (int t = 0; t < numTokens; t++) {
        const float* token = &model.embeddingWeights[tokenIds[t] * EMBEDDING_DIMENSION];
        const float* position = &model.positionEmbeddingWeights[t * EMBEDDING_DIMENSION];
        for (int dim = 0; dim < EMBEDDING_DIMENSION; dim++) {
            embeddings[t * EMBEDDING_DIMENSION + dim] = token[dim] + position[dim];
        }
    }
    return embeddings;
}

int main() {
    loadvocab();
    weights model;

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

        std::cout << prompt;
        for (int step = 0; step < newTokens; step++) {
            if (static_cast<int>(tokens.size()) >= 1024) break;
            tensor embeddings = getTokenEmbeddings(model, tokens);
            int next = GPT(model, static_cast<int>(tokens.size()), embeddings);
            tokens.push_back(next);
            std::cout << gettokenfromTokenId(next) << std::flush;
            if (next == eos) break;
        }
        std::cout << "\n";
    }
}