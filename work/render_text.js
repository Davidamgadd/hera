const { chromium } = require('playwright');
(async () => {
  const dir = process.argv[2];
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1200, height: 2400 }, deviceScaleFactor: 1 });
  await p.goto('file://' + dir + '/work/text.html');
  await p.evaluate(() => document.fonts.ready);
  await p.waitForTimeout(300);
  for (const id of ['hook1','hook2','lab1','lab2','lab3','cta']) {
    await p.locator('#' + id).screenshot({ path: dir + '/text/' + id + '.png', omitBackground: true });
  }
  console.log(await p.evaluate(() => [...document.fonts].map(f => f.family + ' ' + f.weight + ' ' + f.status).join(', ')));
  await b.close();
})();
