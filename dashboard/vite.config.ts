import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// base './' => the built dist/ works from any folder (HashRouter, no server rewrites needed)
export default defineConfig({
  base: './',
  plugins: [react()],
  server: { port: 5173 },
});
