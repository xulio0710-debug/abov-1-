#pragma once
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

// Mastering limiter: 5 ms lookahead, estimated inter-sample peaks, two-stage release and
// a doubly smoothed gain curve. Short peaks recover fast (punch); sustained level uses the
// slow stage (little distortion). The peak estimate is not a certified true-peak meter.
struct Limiter {
    static constexpr int N = 4096, D = 4;   // D: extra delay used by the peak estimator
    float dl[2][N]{}, mv[N]{}, box1[N]{}, box2[N]{}, h[2][8]{}, fir[3][8]{};
    int64_t mi[N]{}, n = 0; int head = 0, tail = 0, L = 240, L1 = 120, L2 = 121, W = 720;
    double sum1 = 0, sum2 = 0; float env = 1, slow = 1, rel = 0, sAtk = 0, sRel = 0;
    void prepare (double sr) {
        L = juce::jlimit (2, N / 4, (int) std::round (sr * 0.005)); L1 = L / 2; L2 = L - L1 + 1;
        W = juce::jlimit (L, N - 2, L + (int) std::round (sr * 0.010));
        auto coef = [sr] (double sec) { return 1.f - (float) std::exp (-1.0 / (sec * sr)); };
        rel = coef (0.035); sAtk = coef (0.08); sRel = coef (0.3);
        for (int p = 0; p < 3; ++p) {   // windowed sinc for the points 1/4, 1/2 and 3/4 between samples
            const double frac = (p + 1) * 0.25; double total = 0;
            for (int k = 0; k < 8; ++k) {
                const double t = k - 3 - frac, x = juce::MathConstants<double>::pi * t;
                const double v = std::sin (x) / x * (0.5 + 0.5 * std::cos (x / 4.0));
                fir[p][k] = (float) v; total += v;
            }
            for (int k = 0; k < 8; ++k) fir[p][k] /= (float) total;
        }
        for (auto& c : dl) std::fill (c, c + N, 0.f);
        for (auto& c : h) std::fill (c, c + 8, 0.f);
        std::fill (box1, box1 + N, 1.f); std::fill (box2, box2 + N, 1.f);
        sum1 = L1; sum2 = L2; env = slow = 1; n = 0; head = tail = 0;
    }
    float process (float& l, float& r, float ceiling, bool on) {
        float pk = 0, cur[2], in[2] = { l, r };
        for (int c = 0; c < 2; ++c) {
            for (int k = 0; k < 7; ++k) h[c][k] = h[c][k + 1];
            h[c][7] = in[c]; cur[c] = h[c][3];
            pk = juce::jmax (pk, std::abs (h[c][3]), std::abs (h[c][4]));
            for (int p = 0; p < 3; ++p) {
                float v = 0;
                for (int k = 0; k < 8; ++k) v += fir[p][k] * h[c][k];
                pk = juce::jmax (pk, std::abs (v));
            }
        }
        const float t = (on && pk > ceiling) ? ceiling / pk : 1.f;
        while (head != tail && mv[(tail + N - 1) % N] >= t) tail = (tail + N - 1) % N;
        mv[tail] = t; mi[tail] = n; tail = (tail + 1) % N;
        while (mi[head] < n - W) head = (head + 1) % N;
        env = juce::jmin (mv[head], env + (1.f - env) * rel);
        slow += (env < slow ? sAtk : sRel) * (env - slow);
        const float e = juce::jmin (env, slow);
        const int p1 = (int) (n % L1), p2 = (int) (n % L2);
        sum1 += e - box1[p1]; box1[p1] = e;
        const float a1 = (float) (sum1 / L1);
        sum2 += a1 - box2[p2]; box2[p2] = a1;
        const float g = juce::jmin (1.f, (float) (sum2 / L2));
        const int w = (int) (n % N), rd = (int) ((n + N - L) % N);
        dl[0][w] = cur[0]; dl[1][w] = cur[1];
        l = dl[0][rd] * g; r = dl[1][rd] * g;
        if (on) { l = juce::jlimit (-ceiling, ceiling, l); r = juce::jlimit (-ceiling, ceiling, r); }
        ++n; return g;
    }
};

class AbovProcessor : public juce::AudioProcessor {
public:
    AbovProcessor();
    void prepareToPlay (double, int) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout&) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "ABOV"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;
    juce::AudioProcessorParameter* getBypassParameter() const override { return apvts.getParameter ("bypass"); }

    juce::AudioProcessorValueTreeState apvts;
    std::atomic<float> inPk{0}, inRms{0}, outPk{0}, outRms{0}, gr[3]{};
private:
    static juce::AudioProcessorValueTreeState::ParameterLayout layout();
    struct Raw { std::atomic<float> *amount, *mode, *bypass, *scExt, *inputGain, *outputGain, *drive, *ceiling, *band[3], *eqOn, *amountOn, *limOn; } raw {};
    void chunk (float* l, float* r, const float* sl, const float* sr, int n);
    double fs = 48000; int latency = 0;
    juce::SmoothedValue<float> amount, mode, inG, outG, drive, byp, eqSw, limSw;
    juce::dsp::IIR::Filter<float> eq[3][2], body[2];
    float lp[2][2]{}, split[2][2]{}, env[3]{}, sideHp[2]{}, decHp[2]{}, ap[2][4096]{}, satLp[2]{}, dc[2]{}, dcIn[2]{};
    std::unique_ptr<juce::dsp::Oversampling<float>> os;
    juce::dsp::DelayLine<float, juce::dsp::DelayLineInterpolationTypes::None> cleanDelay{4096}, dryDelay{4096};
    Limiter limiter;
    int apLen[2]{ 150, 350 }, apPos[2]{};
};
