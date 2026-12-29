/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        soc: {
          bg: "#070D19",
          sidebar: "#050A14",
          surface: "#0F172A",
          border: "#1E293B",
        },
      },
    },
  },
  plugins: [],
};
