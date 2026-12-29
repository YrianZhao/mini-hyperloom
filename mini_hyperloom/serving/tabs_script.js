const buttons = document.querySelectorAll('button[aria-controls]');
function select(target){
  for (const b of buttons) {
    const active = b === target;
    b.setAttribute('aria-pressed',String(active));
    document.getElementById(b.getAttribute('aria-controls')).hidden = !active;
  }
}
for (const b of buttons) b.addEventListener('click',()=>select(b));
select(buttons[0]);
