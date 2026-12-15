import assert from "node:assert/strict";
import test from "node:test";
import { tabUrl } from "../src/components/creative/media.ts";
import { makeGame } from "../src/components/creative/pairs.ts";
import { examples, oscillator } from "../src/components/creative/experiment.ts";
import { captions } from "../src/components/creative/poster.ts";

test("only known video routes open, without tracking or redirects", () => {
  const target = "https://www.youtube.com/watch?v=ABCDe_1234-";
  for (const url of [target, "https://youtu.be/ABCDe_1234-?si=redacted", "https://m.youtube.com/shorts/ABCDe_1234-"]) {
    assert.equal(tabUrl(url), target);
  }
  assert.equal(tabUrl("https://instagram.com/reel/My_clip/?next=elsewhere"), "https://www.instagram.com/reel/My_clip/");
  for (const url of ["http://youtube.com/watch?v=ABCDe_1234-", "https://youtube.com.invalid/watch?v=ABCDe_1234-",
    "https://www.youtube.com@unknown.invalid/shorts/ABCDe_1234-", "https://user:pw@instagram.com/reel/test/",
    "https://instagram.com:1234/reel/test/", "https://www.youtube.com/watch?v=ABCDe_1234-%26next",
    "javascript:alert(0)", "https://instagram.com/redirect", "https://youtu.be/abc", "file:///tmp/clip.mp4"]) {
    assert.equal(tabUrl(url), "");
  }
});

test("games accept unique pairs as text and ship a fixed offline program", () => {
  const html = makeGame("</title><script>alert(7)</script>", "A | <img onerror=x>\nB | </script>");
  assert.equal(html.match(/<script>/g)?.length, 1);
  assert.equal(html.match(/<\/script>/g)?.length, 1);
  assert(!html.includes("<img"));
  assert(html.includes("&lt;img onerror=x&gt;"));
  assert(html.includes("default-src 'none'"));
  assert(html.includes("form-action 'none'"));
  assert.equal(html.match(/data-pair="/g)?.length, 4);
  for (const bad of ["a|b", "a|b\na|c", "a|b\nc|A", "a|b\nc|", "a|b|c\nd|e", "a|b\nc|" + "x".repeat(41),
    Array.from({length:11}, (_,i)=>"q"+i+"|a"+i).join("\n")]) assert.equal(makeGame("game", bad), "");
});

test("SI physics periods and phase endpoints match closed forms", () => {
  const periods = {pendulum: 2*Math.PI/Math.sqrt(9.81), spring: Math.PI/2, wave: 1};
  for (const [system, example] of Object.entries(examples)) {
    const period = periods[system];
    assert(Math.abs(oscillator(system, example.initial, 0).period - period) < 1e-10);
    for (const value of [example.low, example.initial, example.high]) {
      const t = oscillator(system, value, 0).period;
      assert(Math.abs(oscillator(system, value, t).amplitude - 1) < 1e-10);
      assert(Math.abs(oscillator(system, value, t/2).amplitude + 1) < 1e-10);
    }
  }
});

test("poster captions keep three nonblank lines with Unicode characters intact", () => {
  assert.deepEqual(captions("## Header\n\n- point\r\n" + "🌒".repeat(62) + "\nlast"), ["Header", "point", "🌒".repeat(54)]);
});
