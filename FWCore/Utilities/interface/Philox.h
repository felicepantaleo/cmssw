#ifndef FWCore_Utilities_Philox_h
#define FWCore_Utilities_Philox_h

// Counter-based random numbers: the Philox4x32-10 function of
// Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC 2011, from alpaka.
// The functions have no state, so host code and device code give the same bits.

#include <array>
#include <cstdint>

#include "alpaka/rand/RandPhiloxStateless.hpp"

namespace edm::philox {

  using Counter = std::array<std::uint32_t, 4>;
  using Key = std::array<std::uint32_t, 2>;

  // Philox4x32-10: a bijection of the counter for each key.
  ALPAKA_FN_HOST_ACC inline Counter philox4x32(Counter const& ctr, Key const& key) {
    using Engine = alpaka::rand::PhiloxStateless4x32x10Vector;
    auto const out = Engine::generate(Engine::Counter{ctr[0], ctr[1], ctr[2], ctr[3]}, Engine::Key{key[0], key[1]});
    return Counter{{out[0], out[1], out[2], out[3]}};
  }

  // The 128-bit identifier of the random numbers of one (seed, module, run, lumi, event).
  // Two different events of one (seed, module) always give different identifiers.
  // Event 0 gives the stream of the lumi, lumi 0 and event 0 the stream of the run,
  // and run 0, lumi 0 and event 0 the stream of the job.
  ALPAKA_FN_HOST_ACC inline Counter streamId(
      std::uint32_t seed, std::uint32_t moduleId, std::uint32_t run, std::uint32_t lumi, std::uint64_t event) {
    return philox4x32(Counter{{run, lumi, static_cast<std::uint32_t>(event), static_cast<std::uint32_t>(event >> 32)}},
                      Key{{seed, moduleId}});
  }

  // The random numbers of one stream identifier.
  // The object is trivially copyable: pass it to a kernel by value.
  class EventStream {
  public:
    constexpr explicit EventStream(Counter const& id) : key_{{id[0], id[1]}}, id_{{id[2], id[3]}} {}

    ALPAKA_FN_HOST_ACC EventStream(
        std::uint32_t seed, std::uint32_t moduleId, std::uint32_t run, std::uint32_t lumi, std::uint64_t event)
        : EventStream(streamId(seed, moduleId, run, lumi, event)) {}

    // Four random words for draw block `block` of element `element`.
    // Each (element, block) pair gives a different counter, so the outputs do not repeat.
    ALPAKA_FN_HOST_ACC Counter bits(std::uint32_t element, std::uint32_t block) const {
      return philox4x32(Counter{{block, element, id_[0], id_[1]}}, key_);
    }

  private:
    Key key_;
    std::array<std::uint32_t, 2> id_;
  };

  // Uniform in [0, 1): the 24 high bits of the word times 2^-24.
  // A float has 24 significant bits, so the conversion is exact.
  constexpr float uniformFloat(std::uint32_t word) { return static_cast<float>(word >> 8) * 0x1p-24f; }

  // Uniform in [0, 1): 53 bits (all of high, the 21 high bits of low) times 2^-53.
  // A double has 53 significant bits, so the conversion is exact.
  constexpr double uniformDouble(std::uint32_t low, std::uint32_t high) {
    std::uint64_t const bits53 = (static_cast<std::uint64_t>(high) << 21) | (low >> 11);
    return static_cast<double>(bits53) * 0x1p-53;
  }

  // Uniform in (0, 1): the 23 high bits k of the word give (2k + 1) * 2^-24, the centre of one
  // of 2^23 equal intervals. The conversion is exact, and 0 and 1 do not occur.
  constexpr float openUniformFloat(std::uint32_t word) { return static_cast<float>(2 * (word >> 9) + 1) * 0x1p-24f; }

  // Uniform in (0, 1): the 52 high bits k of (high, low) give (2k + 1) * 2^-53, the centre of one
  // of 2^52 equal intervals. The conversion is exact, and 0 and 1 do not occur.
  constexpr double openUniformDouble(std::uint32_t low, std::uint32_t high) {
    std::uint64_t const bits52 = ((static_cast<std::uint64_t>(high) << 32) | low) >> 12;
    return static_cast<double>(2 * bits52 + 1) * 0x1p-53;
  }

}  // namespace edm::philox

#endif
