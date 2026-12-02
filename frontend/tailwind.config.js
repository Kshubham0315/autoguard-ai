/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#060913",
          900: "#0B1020",
          850: "#10172A",
          800: "#162038",
          700: "#223052"
        }
      }
    }
  },
  plugins: [],
}
