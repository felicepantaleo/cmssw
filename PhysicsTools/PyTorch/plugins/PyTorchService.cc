#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/ActivityRegistry.h"
#include "FWCore/ServiceRegistry/interface/GlobalContext.h"
#include "FWCore/ServiceRegistry/interface/ServiceMaker.h"
#include "PhysicsTools/PyTorch/interface/TorchInterface.h"

#include <torch/csrc/jit/passes/tensorexpr_fuser.h>

class PyTorchService {
public:
  PyTorchService(const edm::ParameterSet& config, edm::ActivityRegistry& registry)
      : tensorExprFuser_(config.getParameter<bool>("tensorExprFuser")) {
    registry.watchPreallocate(this, &PyTorchService::preallocate);
  };
  ~PyTorchService() = default;

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<bool>("tensorExprFuser", false)
        ->setComment(
            "Enable the TorchScript tensor-expression fuser. When false, TorchScript models run without kernels "
            "compiled at run time.");
    descriptions.add("PyTorchService", desc);
    descriptions.setComment("Disable internal PyTorch threading model and set the TorchScript fuser.");
  }

  void preallocate(edm::service::SystemBounds const&) {
    edm::LogInfo("PyTorchService") << "Disabling PyTorch internal threading model. "
                                      "All CPU based operations will run single-threaded. "
                                      "TorchScript tensor-expression fuser: "
                                   << (tensorExprFuser_ ? "enabled" : "disabled") << ".";
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
    torch::jit::setTensorExprFuserEnabled(tensorExprFuser_);
  }

private:
  const bool tensorExprFuser_;
};

DEFINE_FWK_SERVICE(PyTorchService);
