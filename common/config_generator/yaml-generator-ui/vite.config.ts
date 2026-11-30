/*---------------------------------------------------------------------------------------------
 * Copyright (c) 2026 STMicroelectronics.
 * All rights reserved.
 * This software is licensed under terms that can be found in the LICENSE file in
 * the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *--------------------------------------------------------------------------------------------*/

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react-swc";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const configPath = (relativePath: string) =>
  fileURLToPath(new URL(relativePath, import.meta.url));

const currentDir = configPath(".");
const configGeneratorDir = configPath("../");
const commonDir = configPath("../../");
const repoRootDir = configPath("../../../");

const fsAllowList = [
  currentDir,
  configGeneratorDir,
  commonDir,
  repoRootDir,
  configPath("../design-system-main/"),
  configPath("../design-system-main/design-system-main/"),
];

const backendUrl =
  process.env.VITE_YAML_GENERATOR_BACKEND_URL || "http://127.0.0.1:8050";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: "/st-edge-ai-model-configurator/",
  resolve: {
    dedupe: ["react", "react-dom"],
  },
  server: {
    fs: {
      allow: fsAllowList,
    },
    port: 5174,
    proxy: {
      "/api": {
        target: backendUrl,
        changeOrigin: true,
      },
      "/assets": {
        target: backendUrl,
        changeOrigin: true,
      },
      "/_dash-component-suites": {
        target: backendUrl,
        changeOrigin: true,
      },
      "/_dash-dependencies": {
        target: backendUrl,
        changeOrigin: true,
      },
      "/_dash-layout": {
        target: backendUrl,
        changeOrigin: true,
      },
      "/_dash-update-component": {
        target: backendUrl,
        changeOrigin: true,
      },
      "/_favicon.ico": {
        target: backendUrl,
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
