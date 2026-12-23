// A table wider or taller than its box can be scrolled by keyboard too, but only then takes a stop on the Tab key.
(() => {
  const boxes=document.querySelectorAll('.table-wrap');
  const check=box=>{
    const scrolls=box.scrollWidth>box.clientWidth+1||box.scrollHeight>box.clientHeight+1;
    if(!scrolls){for(const name of ['tabindex','role','aria-label'])box.removeAttribute(name);return}
    const part=box.closest('details,section'),title=part&&part.querySelector('summary b,h1,h2,h3');
    box.tabIndex=0;box.setAttribute('role','region');box.setAttribute('aria-label',`Table${title?`: ${title.textContent}`:''}, scrolls`);
  };
  const seen=new ResizeObserver(entries=>entries.forEach(({target})=>check(target.closest('.table-wrap'))));
  boxes.forEach(box=>{seen.observe(box);if(box.firstElementChild)seen.observe(box.firstElementChild)});
})();
