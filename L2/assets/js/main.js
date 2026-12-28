AOS.init();
    window.addEventListener('scroll', function () {
      const header = document.getElementById('header');
      header.classList.toggle('scrolled', window.scrollY > 50);
    });
    const on = (type, el, listener) => {
      let selectEl = document.querySelector(el);
      if (selectEl) selectEl.addEventListener(type, listener);
    }
    document.querySelectorAll('.nav-drop-toggle').forEach(function (t) {
      t.addEventListener('click', function (e) {
        e.preventDefault();
        var li = t.parentElement, open = !li.classList.contains('open');
        document.querySelectorAll('.nav-drop.open').forEach(function (o) {
          o.classList.remove('open'); o.firstElementChild.setAttribute('aria-expanded', 'false');
        });
        li.classList.toggle('open', open);
        t.setAttribute('aria-expanded', open ? 'true' : 'false');
      });
    });
    document.querySelectorAll('.nav-drop').forEach(function (li) {
      li.addEventListener('mouseenter', function () {
        document.querySelectorAll('.nav-drop.open').forEach(function (o) {
          if (o !== li) { o.classList.remove('open'); o.firstElementChild.setAttribute('aria-expanded', 'false'); }
        });
      });
    });
    document.addEventListener('click', function (e) {
      if (e.target.closest('.nav-drop')) return;
      document.querySelectorAll('.nav-drop.open').forEach(function (o) {
        o.classList.remove('open'); o.firstElementChild.setAttribute('aria-expanded', 'false');
      });
    });
    document.addEventListener('keydown', function (e) {
      if (e.key !== 'Escape') return;
      document.querySelectorAll('.nav-drop.open').forEach(function (o) {
        o.classList.remove('open'); o.firstElementChild.setAttribute('aria-expanded', 'false');
      });
    });
    on('click', '.mobile-nav-toggle', function (e) {
      document.querySelector('#navbar').classList.toggle('navbar-mobile')
      this.classList.toggle('bi-list')
      this.classList.toggle('bi-x');this.setAttribute('aria-expanded',document.querySelector('#navbar').classList.contains('navbar-mobile'))
    })
    document.querySelectorAll(".icon-box").forEach(function(box) {
      var link = box.querySelector("h3 a");
      if (link) {
        box.style.cursor = "pointer";
        box.addEventListener("click", function(e) {
          if (!e.target.closest("a")) link.click();
        });
      }
    })
