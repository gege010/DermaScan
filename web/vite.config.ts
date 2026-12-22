import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
// Set DERMASCAN_API when port 8000 is taken.
const api = process.env.DERMASCAN_API ?? 'http://127.0.0.1:8000';
export default defineConfig({
  plugins: [react()],
  server: {
    strictPort: true,
    proxy: {
      '/api': api,
      '/health': api,
      '/ready': api,
    },
  },
});
