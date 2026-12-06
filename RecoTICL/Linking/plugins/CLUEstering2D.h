#ifndef RecoTICL_Linking_CLUEstering2D_h
#define RecoTICL_Linking_CLUEstering2D_h

#include <memory>
#include <vector>

namespace ticl {

  // CLUE in two dimensions with the CLUEstering external on the serial host backend. Density: the sum of the weights
  // within dc (flat kernel of height 1, the point itself included). Nearest higher: the closest point of higher density
  // within dm. Seed: no higher point within dm and density >= rhoc. Outlier: no higher point within dm and density
  // < rhoc. Followers take the cluster of their nearest higher. With periodicY, y has the period 2 pi and must be in
  // [0, 2 pi). The clusterer is kept from call to call.
  class CLUEstering2D {
  public:
    CLUEstering2D(float dc, float rhoc, float dm, bool periodicY);
    ~CLUEstering2D();
    CLUEstering2D(const CLUEstering2D &) = delete;
    CLUEstering2D &operator=(const CLUEstering2D &) = delete;
    CLUEstering2D(CLUEstering2D &&) = delete;
    CLUEstering2D &operator=(CLUEstering2D &&) = delete;

    // The cluster index of each point, -1 for an outlier.
    std::vector<int> run(const std::vector<float> &x, const std::vector<float> &y, const std::vector<float> &weight);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
  };

}  // namespace ticl

#endif
