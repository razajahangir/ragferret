import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
  server: {
    proxy: {
      "/collections": "http://127.0.0.1:8080",
      "/search": "http://127.0.0.1:8080",
      "/settings": "http://127.0.0.1:8080",
      "/benchmarks": "http://127.0.0.1:8080",
      "/health": "http://127.0.0.1:8080",
      "/version": "http://127.0.0.1:8080",
    },
  },
});
