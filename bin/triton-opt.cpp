#ifdef TRITON_MCPU_INTEGRATED
#include "mcpu/Registration.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

static void registerTritonDialects(mlir::DialectRegistry &registry) {
  mlir::registerAllDialects(registry);
  mlir::registerAllPasses();
  registry.insert<mlir::triton::TritonDialect>();
  mlir::mcpu::registerMCPUCompiler(registry);
}
#else
#include "./RegisterTritonDialects.h"
#endif

#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registerTritonDialects(registry);

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "Triton (GPU) optimizer driver\n", registry));
}
