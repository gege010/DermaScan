import { defineConfig } from '@playwright/test';
import base from './playwright.config';

/** Captures the README pictures from the running app: npm run screens */
export default defineConfig({
  ...base,
  testMatch: 'screens.ts',
  workers: 1,
  timeout: 120_000,
  projects: [{ name: 'screens', use: { deviceScaleFactor: 2 } }],
});
