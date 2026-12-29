// The chat sleeps when nobody uses it and takes most of a minute to wake up. Someone who stays on this page for a few
// seconds may open the chat next, so it is woken now. Once per visit.
(() => {
  if(['localhost','127.0.0.1'].includes(location.hostname))return;
  setTimeout(()=>{
    try{if(document.hidden||sessionStorage.getItem('chat-woken'))return;sessionStorage.setItem('chat-woken','1')}catch{return}
    fetch('https://ask.greendune-47fec9d4.swedencentral.azurecontainerapps.io/health',{mode:'no-cors'}).catch(()=>{});
  },5000);
})();
