import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteSingleFile } from "vite-plugin-singlefile";

const launcher = process.env.INFERNIX_LAUNCHER_URL ?? "http://127.0.0.1:1234";

export default defineConfig({
  plugins: [react(), viteSingleFile()],
  build: {
    target: "es2022",
    reportCompressedSize: false,
    chunkSizeWarningLimit: 4096,
  },
  server: {
    port: 5173,
    proxy: {
      "/launcher": { target: launcher, changeOrigin: true },
      "/v1": { target: launcher, changeOrigin: true },
      "/health": { target: launcher, changeOrigin: true },
    },
  },
});
