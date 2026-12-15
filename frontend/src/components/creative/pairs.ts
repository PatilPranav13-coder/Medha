// The executable is a fixed, reviewed template. All author input is escaped HTML text.
function text(s: string) {
  return s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

export function makeGame(title: string, lines: string) {
  const pairs = lines.split("\n").filter(line => line.trim()).map(line => line.split("|").map(s => s.trim()));
  const words = pairs.flat();
  if (pairs.length < 2 || pairs.length > 10 || pairs.some(pair => pair.length !== 2) ||
    words.some(value => !value || value.length > 40) || new Set(words.map(x => x.toLowerCase())).size !== words.length)
    return "";
  const buttons = words.map((label, i) => '<button class="tile" data-pair="' + Math.floor(i/2) + '"><span>' + text(label) + '</span></button>').join("");
  return `<!doctype html><html lang="en"><head><meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>${text(title)}</title>
<style>
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at top left,#13394a,#081222);color:#f9fcff;font-family:system-ui,sans-serif;padding:22px;min-height:100vh}
main{max-width:730px;margin:auto}h1{font-size:23px;margin:5px 0;overflow-wrap:anywhere}header{display:flex;justify-content:space-between;gap:12px;align-items:center}
small{letter-spacing:2px;color:#86e1c4}p{color:#c2d7e9;font-size:14px}button{color:inherit;font:inherit;cursor:pointer;border:1px solid #6784ac;border-radius:12px;padding:8px;background:#20334c}
#board{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.tile{min-height:65px;background:linear-gradient(135deg,#344b7d,#1f3561);font-size:14px;overflow-wrap:anywhere;transition:background .2s}
.tile:before{content:"✦";display:block;color:#99b7ff;font-size:23px}.tile span{display:none}.tile.show:before{display:none}.tile.show span{display:inline}
.tile.show{background:#d7e4ff;color:#14203b}.tile:disabled{background:#85dec1;color:#052d33;cursor:default}button:focus-visible{outline:3px solid #ffb258}
@media(max-width:420px){#board{grid-template-columns:repeat(3,minmax(0,1fr))}}
</style></head><body><main><header><div><small>MEDHA / MATCH</small><h1>${text(title)}</h1></div><button id="again">Restart</button></header>
<p id="score" role="status"></p><div id="board">${buttons}</div></main>
<script>
const board=document.querySelector('#board'),score=document.querySelector('#score');
const cards=Array.from(board.children);let open=[],moves=0,found=0,waiting;
function status(){score.textContent=(found===cards.length/2?'You won! ':'Find the pairs · ')+found+' / '+cards.length/2+' matched · '+moves+' moves'}
function reset(){clearTimeout(waiting);moves=found=0;open=[];
for(let i=cards.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[cards[i],cards[j]]=[cards[j],cards[i]]}
cards.forEach((card,i)=>{board.appendChild(card);card.className='tile';card.disabled=false;card.setAttribute('aria-label','Card '+(i+1))});status()}
document.querySelector('#again').onclick=reset;
for(const card of cards)card.onclick=()=>{
if(open.length===2||open.includes(card)||card.disabled)return;
open.push(card);card.classList.add('show');card.removeAttribute('aria-label');
if(open.length<2)return;moves++;
if(open[0].dataset.pair===card.dataset.pair){found++;for(const el of open)el.disabled=true;open=[]}
else waiting=setTimeout(()=>{for(const el of open){el.classList.remove('show');el.setAttribute('aria-label','Card '+(cards.indexOf(el)+1))}open=[]},1000);
status()};
reset();
</script></body></html>`;
}
