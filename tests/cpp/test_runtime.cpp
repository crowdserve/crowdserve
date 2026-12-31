
#include "runtime.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace crowdserve {
namespace {
constexpr std::size_t kBlockSize = 16;
constexpr std::uint64_t kNamespaceHash = 123456789ULL;

std::vector<std::int32_t> make_tokens(std::size_t count, std::int32_t start = 1000) {
    std::vector<std::int32_t> tokens;
    tokens.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        tokens.push_back(start + static_cast<std::int32_t>(i));
    }
    return tokens;
}

Runtime make_runtime(
    std::size_t num_blocks = 64,
    std::size_t max_model_len = 4096,
    std::size_t max_num_seqs = 8,
    bool enable_prefix_caching = true,
    bool enable_reply_caching = false
) {
    return Runtime(
        num_blocks,
        kBlockSize,
        max_model_len,
        max_model_len < 4096 ? 4096 : max_model_len,
        max_num_seqs,
        kNamespaceHash,
        enable_prefix_caching,
        enable_reply_caching
    );
}

TEST(RuntimeTest, AddRequestRejectsInvalidRequests) {
    Runtime runtime = make_runtime(4, 100);
    runtime.add_request(1, make_tokens(5), 4);

    EXPECT_THROW(runtime.add_request(1, make_tokens(5), 4), std::invalid_argument);
    EXPECT_THROW(runtime.add_request(2, {}, 4), std::invalid_argument);
    EXPECT_THROW(runtime.add_request(3, make_tokens(5), 0), std::invalid_argument);
    EXPECT_THROW(runtime.add_request(4, make_tokens(90), 11), std::invalid_argument);
    EXPECT_THROW(runtime.add_request(5, make_tokens(60), 10), std::invalid_argument);

    runtime.add_request(6, make_tokens(60), 4);
    EXPECT_EQ(runtime.stats().at("num_waiting"), 2U);
}

TEST(RuntimeTest, RaiseMaxNewTokensChecksTheLimits) {
    Runtime runtime = make_runtime(4, 100);
    runtime.add_request(1, make_tokens(50), 2);
    runtime.add_request(2, make_tokens(5), 2);

    EXPECT_THROW((void)runtime.raise_max_new_tokens(9, 4), std::invalid_argument);
    EXPECT_TRUE(runtime.raise_max_new_tokens(1, 14));
    EXPECT_FALSE(runtime.raise_max_new_tokens(1, 15));
    EXPECT_FALSE(runtime.raise_max_new_tokens(2, 96));
    EXPECT_TRUE(runtime.raise_max_new_tokens(1, 0));
}

TEST(RuntimeTest, RaisedLimitIsUsedAndNeverLowered) {
    Runtime runtime = make_runtime();
    runtime.add_request(1, make_tokens(5), 1);
    EXPECT_TRUE(runtime.raise_max_new_tokens(1, 3));
    EXPECT_TRUE(runtime.raise_max_new_tokens(1, 2));

    (void)runtime.schedule();
    runtime.update({7}, {});
    (void)runtime.schedule();
    EXPECT_TRUE(runtime.raise_max_new_tokens(1, 4));
    runtime.update({7}, {});
    (void)runtime.schedule();
    runtime.update({7}, {});
    (void)runtime.schedule();
    EXPECT_THROW(runtime.update({7}, {}), std::invalid_argument);
    runtime.update({7}, {1});

    EXPECT_EQ(runtime.stats().at("active_blocks"), 0U);
    EXPECT_THROW((void)runtime.raise_max_new_tokens(1, 5), std::invalid_argument);
}

TEST(RuntimeTest, ScheduleWhenIdleIsEmpty) {
    Runtime runtime = make_runtime();
    const SchedulerOutput output = runtime.schedule();

    EXPECT_TRUE(output.request_ids.empty());
    EXPECT_TRUE(output.input_token_ids.empty());
    EXPECT_EQ(output.query_start_loc, std::vector<std::int32_t>{0});
    EXPECT_EQ(output.block_table_width, 0U);
}

TEST(RuntimeTest, UpdateWithoutScheduleThrowsRuntimeError) {
    Runtime runtime = make_runtime();
    EXPECT_THROW(runtime.update({}, {}), std::runtime_error);
}

TEST(RuntimeTest, PrefillThenDecodeThenFinish) {
    Runtime runtime = make_runtime();
    runtime.add_request(1, make_tokens(16), 4);

    const SchedulerOutput prefill = runtime.schedule();
    ASSERT_EQ(prefill.request_ids, std::vector<std::uint64_t>{1});
    EXPECT_EQ(prefill.is_prefill, std::vector<std::uint8_t>{1});
    EXPECT_EQ(prefill.positions.size(), 16U);
    EXPECT_EQ(prefill.block_table_width, 1U);
    runtime.update({100}, {});

    const SchedulerOutput decode = runtime.schedule();
    EXPECT_EQ(decode.input_token_ids, std::vector<std::int32_t>{100});
    EXPECT_EQ(decode.positions, std::vector<std::int32_t>{16});
    EXPECT_EQ(decode.context_lens, std::vector<std::int32_t>{17});
    ASSERT_EQ(decode.block_table_width, 2U);
    EXPECT_EQ(
        decode.slot_mapping,
        std::vector<std::int64_t>{static_cast<std::int64_t>(decode.block_tables[1]) * 16}
    );
    runtime.update({101}, {1});

    const auto stats = runtime.stats();
    EXPECT_EQ(stats.at("active_blocks"), 0U);
    EXPECT_EQ(stats.at("num_running"), 0U);
}

TEST(RuntimeTest, SharedPrefixIsReusedAfterTheFirstRequestFinishes) {
    Runtime runtime = make_runtime();
    std::vector<std::int32_t> first = make_tokens(40);
    std::vector<std::int32_t> second = first;
    for (std::int32_t token : make_tokens(5, 5000)) {
        first.push_back(token);
    }
    for (std::int32_t token : make_tokens(5, 6000)) {
        second.push_back(token);
    }

    runtime.add_request(1, first, 1);
    runtime.schedule();
    runtime.update({0}, {1});

    runtime.add_request(2, second, 1);
    const SchedulerOutput output = runtime.schedule();

    EXPECT_EQ(output.num_cached_tokens, std::vector<std::int32_t>{32});
    ASSERT_FALSE(output.positions.empty());
    EXPECT_EQ(output.positions.front(), 32);
    EXPECT_EQ(output.positions.size(), 13U);
    EXPECT_EQ(runtime.stats().at("reused_tokens"), 32U);
}

TEST(RuntimeTest, NewestRequestIsPreemptedAndResumes) {
    Runtime runtime = make_runtime(3);
    runtime.add_request(1, make_tokens(17), 10);
    runtime.add_request(2, make_tokens(16, 2000), 10);
    runtime.schedule();
    runtime.update({50, 60}, {});

    const SchedulerOutput squeezed = runtime.schedule();
    EXPECT_EQ(squeezed.request_ids, std::vector<std::uint64_t>{1});
    EXPECT_EQ(runtime.stats().at("num_preemptions"), 1U);
    runtime.update({51}, {1});

    const SchedulerOutput resumed = runtime.schedule();
    EXPECT_EQ(resumed.request_ids, std::vector<std::uint64_t>{2});
    EXPECT_EQ(resumed.num_cached_tokens, std::vector<std::int32_t>{16});
    EXPECT_EQ(resumed.input_token_ids, std::vector<std::int32_t>{60});
    EXPECT_EQ(resumed.positions, std::vector<std::int32_t>{16});
}

TEST(RuntimeTest, StatsHasSpecSection10Keys) {
    const auto stats = make_runtime(64).stats();

    std::set<std::string> keys;
    for (const auto& [key, value] : stats) {
        keys.insert(key);
    }
    EXPECT_EQ(
        keys,
        (std::set<std::string>{
            "prefix_cache_queries",
            "prefix_cache_hits",
            "reused_tokens",
            "free_blocks",
            "cached_blocks",
            "active_blocks",
            "num_waiting",
            "num_running",
            "num_preemptions",
            "num_evictions",
        })
    );
    EXPECT_EQ(stats.at("free_blocks"), 64U);
}

class RandomWorkloadTest : public ::testing::TestWithParam<bool> {};

TEST_P(RandomWorkloadTest, PreemptsAndReleasesEverything) {
    constexpr std::size_t kNumBlocks = 12;
    constexpr std::size_t kMaxModelLen = 128;
    constexpr std::size_t kMaxNumSeqs = 5;

    for (std::uint32_t seed = 0; seed < 10; ++seed) {
        SCOPED_TRACE("seed " + std::to_string(seed));
        std::mt19937 rng(seed);
        auto uniform = [&rng](int low, int high) {
            return std::uniform_int_distribution<int>(low, high)(rng);
        };

        Runtime runtime = make_runtime(kNumBlocks, kMaxModelLen, kMaxNumSeqs, true, GetParam());
        const std::vector<std::vector<std::int32_t>> prefixes = {
            make_tokens(32, 1000), make_tokens(16, 2000), {}};

        std::unordered_map<std::uint64_t, std::pair<std::size_t, std::size_t>> live;
        std::unordered_map<std::uint64_t, std::vector<std::int32_t>> histories;
        std::vector<std::int32_t> last_history;
        std::uint64_t next_id = 0;

        auto step = [&]() {
            const SchedulerOutput output = runtime.schedule();
            if (output.request_ids.empty()) {
                return false;
            }
            std::vector<std::int32_t> sampled;
            std::vector<std::uint64_t> finished;
            for (std::uint64_t id : output.request_ids) {
                auto& [outputs, max_new] = live.at(id);
                ++outputs;
                sampled.push_back(uniform(0, 99));
                histories.at(id).push_back(sampled.back());
                if (outputs == max_new || uniform(0, 29) == 0) {
                    finished.push_back(id);
                }
            }
            runtime.update(sampled, finished);
            for (std::uint64_t id : finished) {
                last_history = histories.at(id);
                live.erase(id);
            }
            return true;
        };

        for (int op = 0; op < 200; ++op) {
            const int roll = uniform(0, 99);
            if (roll < 35) {
                std::vector<std::int32_t> prompt =
                    prefixes[static_cast<std::size_t>(uniform(0, 2))];
                for (std::int32_t token : make_tokens(
                         static_cast<std::size_t>(uniform(1, 40)), uniform(3000, 9000))) {
                    prompt.push_back(token);
                }
                if (uniform(0, 9) < 4 && last_history.size() < 80) {
                    prompt = last_history;
                    prompt.push_back(uniform(3000, 9000));
                }
                const auto max_new = static_cast<std::size_t>(uniform(1, 50));
                const std::size_t total = prompt.size() + max_new;
                if (total <= kMaxModelLen && (total + kBlockSize - 1) / kBlockSize <= kNumBlocks) {
                    runtime.add_request(next_id, prompt, max_new);
                    live[next_id] = {0, max_new};
                    histories[next_id] = prompt;
                    ++next_id;
                }
            } else if (roll < 90) {
                step();
            } else if (!live.empty()) {
                auto it = live.begin();
                std::advance(it, uniform(0, static_cast<int>(live.size()) - 1));
                runtime.abort(it->first);
                live.erase(it);
            }

            const auto stats = runtime.stats();
            ASSERT_EQ(
                stats.at("free_blocks") + stats.at("cached_blocks") + stats.at("active_blocks"),
                kNumBlocks
            );
            ASSERT_LE(stats.at("num_running"), kMaxNumSeqs);
        }

        while (!live.empty()) {
            ASSERT_TRUE(step()) << "requests left waiting with nothing running";
        }

        const auto stats = runtime.stats();
        EXPECT_EQ(stats.at("active_blocks"), 0U);
        EXPECT_EQ(stats.at("num_waiting"), 0U);
        EXPECT_EQ(stats.at("num_running"), 0U);
        EXPECT_GT(stats.at("num_preemptions"), 0U);
    }
}

INSTANTIATE_TEST_SUITE_P(ReplyCaching, RandomWorkloadTest, ::testing::Bool());

TEST(RuntimeTest, SecondTurnReusesTheReplyOnlyWithReplyCaching) {
    for (const bool reply_caching : {false, true}) {
        Runtime runtime = make_runtime(64, 4096, 8, true, reply_caching);
        std::vector<std::int32_t> history = make_tokens(20);
        runtime.add_request(1, history, 29);
        for (std::int32_t token : make_tokens(29, 5000)) {
            runtime.schedule();
            history.push_back(token);
            runtime.update(
                {token},
                history.size() == 49 ? std::vector<std::uint64_t>{1}
                                     : std::vector<std::uint64_t>{}
            );
        }

        history.push_back(9000);
        runtime.add_request(2, history, 1);
        EXPECT_EQ(
            runtime.schedule().num_cached_tokens,
            std::vector<std::int32_t>{reply_caching ? 48 : 16}
        );
    }
}

TEST(RuntimeTest, ReplyCachingNeedsPrefixCaching) {
    EXPECT_THROW(make_runtime(64, 4096, 8, false, true), std::invalid_argument);
}

}
}
