import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  // Keep supporting the REACT_APP_* variables documented in the README.
  const env = loadEnv(mode, process.cwd(), 'REACT_APP_');
  const envNames = [
    'REACT_APP_API_URL',
    'REACT_APP_EXECUTION_TIMEOUT_WARNING',
    'REACT_APP_MAX_EXECUTION_TIME',
  ];

  return {
    plugins: [react()],
    define: Object.fromEntries(
      envNames.map((name) => [`process.env.${name}`, JSON.stringify(env[name] ?? '')])
    ),
    // Components use JSX inside .js files.
    esbuild: { loader: 'jsx', include: /src\/.*\.jsx?$/, exclude: [] },
    optimizeDeps: { esbuildOptions: { loader: { '.js': 'jsx' } } },
    server: { host: 'localhost', port: 3000, strictPort: true },
    build: { outDir: 'build' },
  };
});
