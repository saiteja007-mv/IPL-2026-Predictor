// Cross-platform wrapper for: openapi-typescript $NEXT_PUBLIC_API_URL/openapi.json -o src/lib/api-types.ts
import { spawnSync } from "node:child_process";

const base = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const result = spawnSync(
  "npx",
  ["openapi-typescript", `${base}/openapi.json`, "-o", "src/lib/api-types.ts"],
  { stdio: "inherit", shell: true },
);
process.exit(result.status ?? 1);
