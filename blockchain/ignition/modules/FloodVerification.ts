import { buildModule } from "@nomicfoundation/hardhat-ignition/modules";

const FloodVerificationModule = buildModule(
  "FloodVerificationModule",
  (m) => {
    const floodVerification = m.contract("FloodVerification");

    return { floodVerification };
  }
);

export default FloodVerificationModule;