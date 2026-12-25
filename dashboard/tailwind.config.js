/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: { sans: ['Segoe UI', 'system-ui', 'Roboto', 'Helvetica', 'Arial', 'sans-serif'], mono: ['Consolas', 'ui-monospace', 'monospace'] },
    },
  },
  plugins: [],
};
