import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
export default defineConfig({ plugins: [vue()], server: { proxy: { '/api': 'http://127.0.0.1:8770' } },
  build: { rollupOptions: { output: { manualChunks: { vue: ['vue'], charts: ['echarts/core','echarts/charts','echarts/components','echarts/renderers'] } } } } })
