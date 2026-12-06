#ifndef RecoTICL_Linking_TracksterLinkingbyCLUEstering_h
#define RecoTICL_Linking_TracksterLinkingbyCLUEstering_h

#include <memory>
#include <string>
#include <vector>

#include "FWCore/Framework/interface/ConsumesCollector.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "Geometry/HGCalCommonData/interface/HGCalDDDConstants.h"
#include "Geometry/Records/interface/IdealGeometryRecord.h"
#include "RecoTICL/Linking/interface/TracksterLinkingAlgoBase.h"
#include "RecoTICL/Linking/plugins/CLUEstering2D.h"

namespace ticl {

  // Jet regions: CLUE in two dimensions on the points of ticl::jetRegionPoints, one clustering per endcap side, with
  // weight the raw energy, density radius criticalDistance, seed density criticalDensity and nearest-higher and
  // outlier distance maxDistance. Each cluster gives one trackster, the merge of its member tracksters, with the
  // indices of its members in the concatenated input. Outliers are in no region. The regions of the side z < 0 come
  // first, each side in the order of the cluster index. With coordinates "face", the plane is the front face of HGCAL
  // (waferZ of layer 1).
  class TracksterLinkingbyCLUEstering : public TracksterLinkingAlgoBase {
  public:
    TracksterLinkingbyCLUEstering(const edm::ParameterSet &conf,
                                  edm::ConsumesCollector iC,
                                  cms::Ort::ONNXRuntime const *onnxRuntime = nullptr);
    ~TracksterLinkingbyCLUEstering() override;

    void linkTracksters(const Inputs &input,
                        std::vector<Trackster> &resultTracksters,
                        std::vector<std::vector<unsigned int>> &linkedResultTracksters,
                        std::vector<std::vector<unsigned int>> &linkedTracksterIdToInputTracksterId) override;

    void initialize(const HGCalDDDConstants *hgcons,
                    const ticlgeom::Tools rhtools,
                    const edm::ESHandle<MagneticField> bfieldH,
                    const edm::ESHandle<Propagator> propH) override {}

    void setEvent(edm::Event &iEvent, edm::EventSetup const &iEventSetup) override;

    static void fillPSetDescription(edm::ParameterSetDescription &iDesc);

  private:
    const bool face_;
    const edm::ESGetToken<HGCalDDDConstants, IdealGeometryRecord> hgcons_token_;
    double zFace_ = 0.;
    CLUEstering2D clue_;
  };

}  // namespace ticl

#endif
