---
layout: page
title: "Projects"
permalink: /projects/
nav: true
nav_order: 3
description: A small set of engineering projects in retrieval, agent workflows, and research-adjacent tooling.
---

{% assign sorted_projects = site.projects | sort: "importance" %}

{% for project in sorted_projects %}

  <section class="ed-row">
    <h2><a href="{{ project.url | relative_url }}">{{ project.title }}</a></h2>
    <div>
      <p>{{ project.description }}</p>
      <p class="ed-links">
        {% if project.demo %}<a href="{{ project.demo }}">Live demo</a>{% endif %}
        {% if project.github %}<a href="{{ project.github }}">Code</a>{% endif %}
        <a href="{{ project.url | relative_url }}">How it works</a>
      </p>
    </div>
  </section>
{% endfor %}
