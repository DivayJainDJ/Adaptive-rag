# Public portfolio demo

The tested local setup is described in the [README](../README.md#docker). For a free, short public demo, keep the existing Compose stack and native Ollama on the Mac. Put a Tailscale Funnel HTTPS endpoint in front of Nginx on port 8080. Ollama stays on the Mac and SQLite and FAISS stay on disk. The Mac must stay awake and online. This shares the cost of the Mac's existing compute and network connection, and the tunnel does not supply GPU capacity. Check the [Tailscale free plan](https://tailscale.com/pricing) and [Funnel requirements](https://tailscale.com/docs/features/tailscale-funnel).

## Proposed setup

1. Install the Funnel-compatible macOS Tailscale client and enable MagicDNS and HTTPS. Have the tailnet owner enable Funnel for this machine.
2. Build the frontend and pull Qwen 2.5 3B using the README commands. Start Compose under a separate project name, with fresh volumes and demo files only. Use this local override to require HTTPS cookies in the public demo.

   ```yaml
   services:
     api:
       environment:
         KNOWLEDGEOPS_SECURE_COOKIE: "1"
   ```

   With the override saved as `/tmp/knowledgeops-demo.yaml`, run:

   ```sh
   docker compose -p knowledgeops-demo -f compose.yaml -f /tmp/knowledgeops-demo.yaml up --build -d
   curl --fail http://127.0.0.1:8080/api/health
   ```

3. After approval, run `tailscale funnel --bg 8080` and open the issued HTTPS URL. Use the [Funnel CLI reference](https://tailscale.com/docs/reference/tailscale-cli/funnel) to check its status. Forward only the web entry point. Keep Ollama and FastAPI ports private.
4. Verify registration, login, upload, cited answers, logout, and isolation in an incognito window against a disposable account. Verify that the session cookie is marked Secure. Share the URL for a scheduled demo window. The public endpoint permits registration and the Mac has finite inference and storage capacity.
5. Close the public endpoint with `tailscale funnel --https=443 off` after the session. Stop the demo stack with the same Compose files and project name using `down`.

The tunnel is a proposed configuration. Local and Docker behavior were verified without a public tunnel.
