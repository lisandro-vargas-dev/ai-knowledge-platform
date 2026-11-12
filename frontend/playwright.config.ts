import { defineConfig, devices } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const frontendDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(frontendDir, '..');
const dbFilePath = path.join(repoRoot, 'backend', 'e2e_local.db').replace(/\\/g, '/');
const databaseUrl = `sqlite+aiosqlite:///${dbFilePath}`;
const reuseServers = process.env.E2E_REUSE_SERVER === '1';

const backendBootCmd =
  'powershell -NoProfile -Command "' +
  'Remove-Item -Force -ErrorAction SilentlyContinue backend/e2e_local.db; ' +
  '.\\backend\\.venv\\Scripts\\python.exe -m alembic -c backend/alembic.ini upgrade head; ' +
  '.\\backend\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000' +
  '"';

export default defineConfig({
  testDir: './e2e',
  fullyParallel: false,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  workers: 1,
  timeout: 90_000,
  expect: {
    timeout: 15_000,
  },
  reporter: [['list']],
  use: {
    baseURL: 'http://localhost:5173',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    viewport: { width: 1440, height: 900 },
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
  ],
  webServer: [
    {
      command: backendBootCmd,
      cwd: repoRoot,
      url: 'http://127.0.0.1:8000/health',
      reuseExistingServer: reuseServers,
      timeout: 60_000,
      stdout: 'pipe',
      stderr: 'pipe',
      env: {
        ...process.env,
        DATABASE_URL: databaseUrl,
        OPENAI_API_KEY: 'mock-key',
        PYTHONUNBUFFERED: '1',
        ENVIRONMENT: 'development',
        CORS_ORIGINS: '["http://localhost:5173","http://127.0.0.1:5173"]',
      },
    },
    {
      command: 'npm run dev',
      cwd: frontendDir,
      url: 'http://127.0.0.1:5173',
      reuseExistingServer: reuseServers,
      timeout: 60_000,
      stdout: 'pipe',
      stderr: 'pipe',
    },
  ],
});
