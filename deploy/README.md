# How to deploy CrowdServe

From nothing to a running demo at an address like `https://my-demo.duckdns.org`. Plan about 90 minutes for the first time. Afterwards a demo starts with one click.

```
you  ──HTTPS + API key──>  AWS server: Caddy + router  ──HTTPS + Modal key──>  Modal: EngineA, EngineB (one A10 each)
```

- **Modal** runs the two engines on GPUs. They sleep, and cost nothing, while nobody asks them.
- **AWS** runs our router on a small server, and Caddy, which does HTTPS and checks the API key.
- **DuckDNS** gives the server a name, because its address changes at every start.

Why it is built this way is in [`docs/DECISIONS.md`](../docs/DECISIONS.md#the-demo-runs-on-two-clouds).

## What it costs

| Part | Price |
|---|---|
| Two GPUs on Modal | about $2.50 to $2.90 per hour while the server is on, so $5 to $6 for a demo of 2 hours. The free credits of Modal ($30 per month) pay for it first |
| AWS server | about 2 cents per hour while it is on, and $0.64 per month for its disk. New accounts get $100 in credits |
| DuckDNS | free |

**The server switches itself off 2 hours after every start.** Then the engines fall asleep as well. If it stayed on, the engines would cost more than $60 per day, so do not remove this.

## Rules for keys

There are four secrets: the Modal key, the DuckDNS token, the API key of the demo and the SSH key file of the server. All of them stay in files that git ignores (`deploy/.env.json`, `deploy/aws/.env`) or outside the repository (the `.pem` file). Never send them in a chat and never commit them. The check scripts do not print them, so their output can be shared.

## 0. Before you start

You need Python 3.11 or newer, Git, a payment card (AWS asks for one) and a phone for two-factor login. **On Windows, type every command into Git Bash**, not into PowerShell: PowerShell writes the key file in another format.

```bash
git clone https://github.com/crowdserve/crowdserve
cd crowdserve
python -m venv .venv
source .venv/Scripts/activate
python -m pip install "modal>=1.7.1"
```

On Linux and macOS the fourth line is `source .venv/bin/activate`. After opening a new terminal, only `cd` and `source` are needed again.

## 1. The engines on Modal (15 minutes)

1. Create an account at [modal.com](https://modal.com), or use the one you have.
2. On the page "Usage & Billing", set the usage limit to $40. When it is reached, Modal stops everything, also in the middle of a demo.
3. Connect your computer. A browser window opens:

   ```bash
   python -m modal setup
   ```

4. Put the engines on Modal. The first time takes a few minutes:

   ```bash
   python -m modal deploy deploy/modal_engines.py
   ```

   At the end it shows two addresses, one for `EngineA` and one for `EngineB`.

5. Make the Modal key. It goes straight into a file and is not shown:

   ```bash
   python -m modal workspace proxy-tokens create --name crowdserve-demo --json > deploy/.env.json
   ```

6. Allow the key to reach the engines. The first command shows its ID, which starts with `wk-`. Put it into the second one:

   ```bash
   python -m modal workspace proxy-tokens list
   python -m modal workspace proxy-tokens allow wk-ID_OF_THE_KEY main
   ```

7. Check both engines. Each check takes 2 minutes and costs a few cents. Every line has to start with `ok`. If you have an AWS server from an earlier demo, stop it first, because its router keeps the engines awake:

   ```bash
   python deploy/check_engines.py
   python deploy/check_engines.py --engine EngineB
   ```

## 2. A name at DuckDNS (5 minutes)

1. Open [duckdns.org](https://www.duckdns.org) and sign in, for example with GitHub.
2. Type a name under "domains", for example `my-demo`, and click "add domain". Only small letters, digits and hyphens.
3. Keep the page open. The **token** at the top is needed in step 4.

## 3. The server on AWS (40 minutes)

**The account**

1. Create an account at [aws.amazon.com](https://aws.amazon.com) and choose the **free plan**. It ends after some months or when the credits are used up, whichever comes first.
2. Turn on two-factor login: your name at the top right, then "Security credentials", then "Assign MFA device".
3. Set an alert: search for "Budgets" at the top, then "Create budget", "Use a template", "Monthly cost budget", $5 and your e-mail address. It only warns you, it does not stop anything.

**The server**

4. At the top right, choose the region **US East (N. Virginia) us-east-1**. The engines are reached from there.
5. Search for "EC2", open it and click "Launch instance". Choose:

   | Field | Value |
   |---|---|
   | Name | `crowdserve-demo` |
   | Image | Ubuntu Server 24.04 LTS, 64-bit (x86) |
   | Instance type | `t3.micro` |
   | Key pair | "Create new key pair", name `crowdserve-demo`, type ED25519, format `.pem`. The file is downloaded once, keep it |
   | Allow SSH traffic from | **My IP** |
   | Allow HTTPS traffic from the internet | yes |
   | Allow HTTP traffic from the internet | yes, it is needed for the certificate |
   | Storage | 8 GiB gp3 |

   Leave "Shutdown behavior" under "Advanced details" on **Stop**. With "Terminate" the server would be deleted after 2 hours.

6. Click "Launch instance", open the instance and copy its **Public IPv4 address**. Wait until "Status check" has passed.
7. Protect the key file, otherwise SSH refuses it:

   ```bash
   chmod 400 ~/Downloads/crowdserve-demo.pem
   ```

## 4. The router on the server (10 minutes)

1. Write the settings. It asks for the DuckDNS token:

   ```bash
   python deploy/make_env.py --name my-demo
   ```

   For only one engine, at half the GPU price, add `--engines 1`.

2. Install everything on the server, with its address from step 3:

   ```bash
   bash deploy/aws/install.sh 203.0.113.10 ~/Downloads/crowdserve-demo.pem
   ```

   This copies the router to the server, installs Docker and starts the demo. **From now on the GPUs cost money**, until the server is off.

3. Check it from outside:

   ```bash
   python deploy/check.py
   ```

   The first line can take a few minutes, because the engines wake up and the certificate is made. The last check stops one engine on purpose, to see that the other one takes over.

## 5. Use it

The API key for users is `API_KEY` in `deploy/aws/.env`.

```bash
source deploy/aws/.env
curl "https://$DOMAIN/v1/chat/completions" \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is a KV cache?"}], "max_tokens": 100}'
```

Any OpenAI client works too, with `https://my-demo.duckdns.org/v1` as its base URL.

## Every later demo

1. In the AWS console, open EC2, select the instance, "Instance state", "Start instance". Everything else happens by itself. Give it 2 minutes.
2. Run `python deploy/check.py`, or open `https://my-demo.duckdns.org/health` in a browser. It shows `{"status":"ok"}` when an engine is awake.
3. **Afterwards: "Instance state", "Stop instance".** If you forget it, the server does it after 2 hours. "Terminate" deletes the server.

## Reusing a server from ServeLLM

ServeLLM was the name of this project before. If your server has run its demo, stop the old service before step 4, because both routers use the same ports:

```bash
ssh -i ~/Downloads/servellm-demo.pem ubuntu@ADDRESS 'sudo systemctl disable --now servellm-demo'
```

Then follow step 4 with the old `.pem` file. The address is a new one after every start.

## When something does not work

To look at the server: `ssh -i ~/Downloads/crowdserve-demo.pem ubuntu@ADDRESS`. The address is a new one after every start.

| What you see | What to do |
|---|---|
| `the key is refused (401)` | Step 1.6: the key is not allowed for `main` yet |
| `last answer: 503` for more than 5 minutes | `python -m modal container list` shows whether Modal has a GPU for us (`Pending` means not yet), `python -m modal server logs crowdserve-engines/EngineA` shows errors of the engine |
| `sleeping: still awake 600 s after the last request` | The AWS server is on, and its router asks the engines every second how they are. Stop the server, then run `check_engines.py` again |
| `workspace ... is disabled` | The usage limit of Modal is reached |
| `ssh: Connection timed out` | Your own address has changed. EC2, the instance, "Security", the security group, "Edit inbound rules", SSH: choose "My IP" again |
| `UNPROTECTED PRIVATE KEY FILE` | Step 3.7 |
| `DuckDNS did not accept the name or the token` | Run step 4 again with the right name and token |
| `last answer: gaierror` or `SSLError` in `check.py` | The name or the certificate is not ready yet. If it lasts more than 5 minutes, look at the two lines below |
| The demo did not start | On the server: `sudo journalctl -u crowdserve-demo -n 50` |
| Something else on the server | On the server: `cd crowdserve/deploy/aws && sudo docker compose logs --tail 50` |

To change the API key, the name or the number of engines, run both commands of step 4 again.

## Remove everything

1. EC2: "Instance state", "Terminate instance". This also deletes its disk.
2. `python -m modal app stop crowdserve-engines`
3. `python -m modal workspace proxy-tokens delete wk-ID_OF_THE_KEY`
4. Delete `deploy/.env.json`, `deploy/aws/.env` and the `.pem` file.

## What was checked

Both test scripts passed on our own demo, with two engines on Modal and the router on AWS. `check_engines.py` tested each engine: the key, waking up, streaming, clients that leave early, and going to sleep. `check.py` tested the whole demo: the API key, streaming, conversations that stay on one engine, and an engine that fails while requests come in. No request failed.
