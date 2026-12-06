#include "RecoTICL/Linking/plugins/TracksterLinkingbyCLUEstering.h"

#include <algorithm>

#include "FWCore/Utilities/interface/Exception.h"
#include "RecoTICL/Linking/interface/JetRegionPoints.h"

using namespace ticl;

namespace {
  bool faceOf(const std::string &coordinates) {
    if (coordinates == "etaPhi")
      return false;
    if (coordinates == "face")
      return true;
    throw cms::Exception("Configuration") << "TracksterLinkingbyCLUEstering: unknown coordinates " << coordinates;
  }
}  // namespace

TracksterLinkingbyCLUEstering::TracksterLinkingbyCLUEstering(const edm::ParameterSet &conf,
                                                             edm::ConsumesCollector iC,
                                                             cms::Ort::ONNXRuntime const *onnxRuntime)
    : TracksterLinkingAlgoBase(conf, iC),
      face_(faceOf(conf.getParameter<std::string>("coordinates"))),
      hgcons_token_(face_
                        ? iC.esConsumes<HGCalDDDConstants, IdealGeometryRecord>(edm::ESInputTag("", "HGCalEESensitive"))
                        : edm::ESGetToken<HGCalDDDConstants, IdealGeometryRecord>()),
      clue_(conf.getParameter<double>("criticalDistance"),
            conf.getParameter<double>("criticalDensity"),
            conf.getParameter<double>("maxDistance"),
            !face_) {
  if (!(conf.getParameter<double>("criticalDistance") > 0.) || !(conf.getParameter<double>("maxDistance") > 0.))
    throw cms::Exception("Configuration")
        << "TracksterLinkingbyCLUEstering: criticalDistance and maxDistance must be positive";
}

TracksterLinkingbyCLUEstering::~TracksterLinkingbyCLUEstering() = default;

void TracksterLinkingbyCLUEstering::setEvent(edm::Event &, edm::EventSetup const &iEventSetup) {
  if (face_)
    zFace_ = iEventSetup.getData(hgcons_token_).waferZ(1, true);
}

void TracksterLinkingbyCLUEstering::linkTracksters(
    const Inputs &input,
    std::vector<Trackster> &resultTracksters,
    std::vector<std::vector<unsigned int>> &linkedResultTracksters,
    std::vector<std::vector<unsigned int>> &linkedTracksterIdToInputTracksterId) {
  const auto points = jetRegionPoints(input.tracksters, input.layerClusters.size(), face_, zFace_);
  for (int side = 0; side < 2; ++side) {
    const auto clusters = clue_.run(points.c1[side], points.c2[side], points.weight[side]);
    const int nClusters = clusters.empty() ? 0 : *std::max_element(clusters.begin(), clusters.end()) + 1;
    std::vector<std::vector<unsigned int>> members(nClusters);
    for (std::size_t i = 0; i < clusters.size(); ++i)
      if (clusters[i] >= 0)
        members[clusters[i]].push_back(points.index[side][i]);
    for (auto &m : members) {
      if (m.empty())
        continue;
      Trackster merged;
      merged.mergeTracksters(input.tracksters, m);
      linkedResultTracksters.push_back({static_cast<unsigned int>(resultTracksters.size())});
      resultTracksters.push_back(std::move(merged));
      linkedTracksterIdToInputTracksterId.push_back(std::move(m));
    }
  }
}

void TracksterLinkingbyCLUEstering::fillPSetDescription(edm::ParameterSetDescription &iDesc) {
  iDesc.add<std::string>("coordinates", "etaPhi")
      ->setComment("etaPhi: (eta, phi); face: (x, y) [cm] at the HGCAL front face.");
  iDesc.add<double>("criticalDistance", 0.05)->setComment("Density radius, in the units of the coordinates.");
  iDesc.add<double>("criticalDensity", 2.)->setComment("Seed density [GeV].");
  iDesc.add<double>("maxDistance", 0.10)
      ->setComment("Nearest-higher and outlier distance, in the units of the coordinates.");
  TracksterLinkingAlgoBase::fillPSetDescription(iDesc);
}
