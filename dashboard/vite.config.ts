import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
  server: {
    proxy: Object.fromEntries(
      ["/collections", "/search", "/settings", "/benchmarks", "/health", "/version", "/docs"].map((path) => [
        path,
        process.env.RAG_DEV_API || "http://127.0.0.1:8080",
      ]),
    ),
  },
});
