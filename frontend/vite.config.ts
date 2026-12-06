import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs separately on :8000; in production the backend serves ./dist itself.
const backend = "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": backend, "/ws": { target: backend, ws: true } },
  },
  build: { chunkSizeWarningLimit: 1500 },
});
