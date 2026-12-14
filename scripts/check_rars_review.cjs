/**
 * Local display checks, not a benchmark runner. Run after the A800 HTML export.
 * node scripts/check_rars_review.cjs docs/rars_unified/review.html
 * Requires Playwright. RARS_BROWSER may point to an installed Chromium executable.
 */
"use strict";

const assert = require("node:assert/strict");
const {readFileSync, realpathSync, existsSync} = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function main() {
    const file = realpathSync(process.argv[2]);
    const root = realpathSync(path.join(__dirname, ".."));
    const rel = path.relative(root, file).replaceAll("\\", "/");
    assert.ok(rel === "docs/rars_unified/review.html" ||
        /^results\/rars_value\/uj_review[_a-z0-9]+\/results\/unified\/uj_review[_a-z0-9]+\/review\.html$/.test(rel));
    const meta = JSON.parse(readFileSync(path.join(path.dirname(file), "review_manifest.json"), "utf8"));
    const digest = require("node:crypto").createHash("sha256").update(readFileSync(file)).digest("hex");
    assert.equal(digest, meta.review);
    if (rel.startsWith("docs/")) assert.equal(meta.preview, false);
    const browser = await chromium.launch({
        headless: true, executablePath: process.env.RARS_BROWSER || undefined,
        chromiumSandbox: true, args: ["--disable-background-networking"]
    });
    try {
        const context = await browser.newContext({offline: true, viewport: {width: 1440, height: 1024}});
        const page = await context.newPage();
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        page.on("request", req => {if (req.url() !== pathToFileURL(file).href) errors.push(req.url());});
        await page.goto(pathToFileURL(file).href);
        const $ = selector => page.locator(selector);
        const select = (id,value) => $("#"+id).selectOption(value);
        async function check(total, win = "") {
            assert.equal(await $("#list tr").count(), total);
            assert.ok((await $("#metrics").textContent()).includes(win), win);
            assert.ok(!/NaN|undefined|Infinity/.test(await $("main").innerText()));
            assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
            assert.deepEqual(errors, []);
        }
        await check(38,"22 / 3 / 13");
        assert.equal(await $("#banner").isVisible(), meta.preview);
        assert.equal(await $("#paths .pathrow").count(), 8);
        if (!meta.preview && rel.startsWith("docs/")) {
            for (const ref of await $("#sources a").evaluateAll(a => a.map(x => x.getAttribute("href")))) {
                assert.ok(existsSync(path.resolve(path.dirname(file), ref)), ref);
            }
        }
        const shot = process.argv[3];
        if (shot) {
            assert.ok(/^[a-z0-9_-]+$/.test(shot));
            const dest = path.join(root, "results", "rars_value", shot+".png");
            assert.ok(!existsSync(dest));
            await page.screenshot({path: dest});
        }
        await select("metric","auc");
        await check(30,"18 / 0 / 12");
        await select("metric","logloss");
        await check(8,"7 / 0 / 1");
        await select("suite","talent");
        await check(200,"103 / 24 / 73");
        await select("band","long");
        await check(33,"22 / 1 / 10");
        await $("#search").fill("walking-activity");
        await check(1);
        await $("#list button").first().click();
        assert.equal(await $("#subject").textContent(),"walking-activity");
        assert.ok((await $("#paths").innerText()).includes("+3.520"));
        await $("#all").click();
        await $("#search").fill("not_a_benchmark_name");
        assert.equal(await $("#paired").isVisible(),false);
        await $("#search").fill("");
        await select("band","coded");
        await check(12);
        await select("band","negative");
        await check(73);
        await $("#reset").click();
        await select("panel","paper");
        await check(13,"12 / 0 / 1");
        await select("suite","talent");
        await check(100,"81 / 0 / 19");
        assert.equal(await $("#paths .pathrow").count(), meta.preview ? 1 : 8);
        await select("donor","w1");
        assert.ok((await $("#metrics").innerText()).includes("2.065"));
        await select("metric","r2");
        await check(100);
        await select("panel","single");
        await select("metric","rmse");
        await select("donor","w0");
        await check(100,"80 / 0 / 20");
        await page.emulateMedia({colorScheme:"dark"});
        for (const width of [1180, 960, 768, 390, 320]) {
            await page.setViewportSize({width, height: 900});
            await check(100);
        }
        await $("#heading button").first().click();
        await $("#list button").first().click();
        await check(100);
        await $("#reset").click();
        await check(38);
        console.log(JSON.stringify({digest, preview: meta.preview, errors, responsive: true, panels: 3}));
    } finally {
        await browser.close();
    }
}

main().catch(error => {console.error(error); process.exitCode = 1;});
