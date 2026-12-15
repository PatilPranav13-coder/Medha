# Create and learn in Medha

Start the [workspace](WORKSPACE_SETUP.md), sign in and select **Create** by the message box. To work with a completed reply, choose **Export** below it. New browser conversations start in Chat. Generated prompts return to the composer in Chat or Code for review. The other technical modes remain available in the selector. Sending them uses the configured chat model and saves them in the conversation. The creative tools switch off web search and the contribution checkbox when preparing a prompt.

| Tool | Try it | Limits |
|---|---|---|
| Learn & code | Pick a topic and level. Ask for a lesson, quiz, code with tests, matching pairs or slides. Continue in the same chat. | Requires a working language model. Check answers and run code tests in isolation. |
| Export | Edit a draft, separate sections with Markdown headings and download Word, PowerPoint, PDF or Markdown. Fenced code blocks can be downloaded as text. | The server formats up to 20,000 characters, 600 nonblank lines and 64 sections. A presentation has at most 64 slides including the cover. Word preserves characters unavailable in the bundled PDF font. |
| Make a game | Enter 2–10 unique pairs such as `Force \| newton`, or choose **Draft game pairs** in Learn & code and open the reply via **Export**. Preview, play and download the HTML file. | One matching game template. The iframe permits only the template's scripts. User labels are escaped. |
| Simulate | Vary length, stiffness or frequency. Compare the period or wavelength with the displayed equation. Ask for an explanation in chat. | Small-angle pendulum, undamped spring with a 1 kg mass and a constant-speed traveling wave. The drawings illustrate the equations. They are unsuitable for design certification. |
| Image & clip | Choose a palette and title. Edit the first three caption lines from the draft. Play the preview, pause to save a PNG or record six seconds of silent animation. The simulation view exports the same formats. | Local canvas drawing. Keep the tab visible. Recording requires MediaRecorder and canvas capture. The browser chooses WebM or MP4. General prompt-to-image generation requires the existing Project library image plugin and a configured self-hosted service. |
| Photo & video | Choose a JPEG, PNG, WebP or browser-readable MP4, WebM or MOV, then **Analyze file**. Review ranked labels before using them in chat. | One center crop per image or four per video, at 10%, 36%, 63% and 90%. Limits are 16 MiB per photo, 512 MiB per clip and 32 megapixels per decoded frame. No transcription, temporal reasoning, face identification or open-ended visual answers. |

Downloads are local files. Closing the dialog discards unsaved tool edits. Use **Save to library** on a reply to retain its Markdown in a project.

## Optional local image classification

Install the backend requirements and the existing CPU build of PyTorch. From the repository root, select a private, operator-managed model directory outside file uploads.

```bash
python -m pip install -r backend/requirements.txt
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
export MEDHA_VISION_DIR="$PWD/medha_local_llm/checkpoints/vision"
python -m medha_local_llm.vision --out "$MEDHA_VISION_DIR"
```

Only setup downloads the pinned assets. Restart the API with that environment. In Compose, build with `MEDHA_INSTALL_NATIVE=true`, mount the directory read-only and use the container path. Missing assets disable classification. Inference runs on the backend CPU with the public pretrained ResNet-18 classifier. Its three highest softmax scores are relative to 1,000 ImageNet classes. They can all be wrong, especially for unfamiliar subjects, small objects and scenes with many objects. The language model sees only the labels if you send the draft.

For a YouTube watch link, Short or Instagram Reel, select **Open video**, start playback and return to **Share a playing tab**. Choose only a browser tab you have permission to share. Use HTTPS or localhost and a browser that reports the capture surface. The picker determines what is captured. Close any sensitive overlays first. Medha takes up to four central crops over several seconds, stops the tracks on completion or cancellation and accepts no screen or window feed. Protected media may appear black. A link by itself never imports a video or grants account access.

The authenticated endpoints are `POST /api/creative/vision` with exactly 150,528 RGB bytes and `Content-Type: application/octet-stream`, and `POST /api/creative/export/{docx,pptx,pdf}` with JSON fields `title` and `text`. They return predictions or attachments with caching disabled. Both share the existing generation budget of ten requests per minute per IP. Each frame counts once. The server keeps no original media, draft or generated file in these endpoints. The usual request audit records metadata.

## Continue the language adapter

Follow [language model setup](LANGUAGE_TRANSFER.md) through the base download. Use a new output directory. Get the parent from the [published research release](https://github.com/PatilPranav13-coder/Medha/releases/tag/medha-language-2026-12-14).

```bash
parent_dir=$(mktemp -d)
curl -fsSL --retry 3 https://github.com/PatilPranav13-coder/Medha/releases/download/medha-language-2026-12-14/medha-language.zip -o "$parent_dir/parent.zip"
echo "d27ea9e39f0d6f99bc7f9ff33a538d035ce2f9d0074156494ce0c0a5aff9be1b  $parent_dir/parent.zip" | sha256sum -c - &&
python -m zipfile -e "$parent_dir/parent.zip" "$parent_dir"
out="$PWD/reports/tutor"
python -m medha_local_llm.tutor --base "$base" --parent "$parent_dir/medha-language.pt" --out "$out"
```

The trainer checks the parent SHA-256 before loading. It updates 92,160 rank-16 adapter parameters on the frozen 494,032,768-parameter Qwen2.5-0.5B-Instruct base. The revised trainer uses 560 AdamW steps, cosine learning rate decay from 0.0025 to 0.00025 and 32 sampled answer tokens per step. It optimizes next-token cross entropy over answers and their stop tokens. It mixes 168 original training examples with 120 additional code, lesson and evidence examples and 84 examples replayed from the parent training split. Development loss on 42 examples selects the checkpoint.

The [first run](https://github.com/PatilPranav13-coder/Medha/actions/runs/49560413563) at commit `c6d6026` used the 168 training examples alone, 240 AdamW steps and a KL penalty of 0.4 toward the frozen base. Held-out answer loss improved from 0.9004 to 0.2997 but exact answers fell from 21/70 to 16/70. The model failed to finish 8 of 10 code responses and all 10 lesson responses in 48 tokens, and correctly abstained on 0/10 absent measurements. The first checkpoint was rejected.

The original 70 examples serve as a regression set after that diagnosis. A separate audit of 42 questions uses six additional identities, different instructions, a different unit and reversed measurement signs. The trainer never optimizes on either set. These are small, related synthetic tasks. The 210-task capability comparison checks for broader regressions.

The local report compares the unchanged base, released parent and continuation. Tests use greedy exact text and require a stop within 48 tokens. Recall uses scripted history. Python tasks check the spelling of a two-operation function. Lessons check one minutes-to-seconds equation and explanation. Measurement tasks change which of two records to report or ask about a missing record. Other tasks request compact JSON. Names and numbers vary within shared templates. These scores cannot establish general reasoning, programming or teaching skill.

The **Medha lesson continuation** workflow repeats training on standard CPU runners and exercises the new checkpoint through signed-in chat. It publishes `medha-tutor` with the adapter and report. The eight benchmark jobs evaluate the candidate on the existing 210 tasks with the original 512-token budget and isolated coding workers. They verify the previous release archive, task fingerprints and parent digest before comparing against published scores. The `medha-tutor-comparison` artifact counts gains and regressions against the published adapter. A successful job means measurement completed. No automatic deployment occurs. Use the [native loading instructions](LANGUAGE_TRANSFER.md#load-in-the-workspace) for a separate opt-in installation.
