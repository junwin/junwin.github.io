# ramblings
Project just to contain my notes on technology

## Local development (Jekyll)

### Install prerequisites on Linux Mint / Ubuntu

```sh
sudo apt update
sudo apt install ruby-full build-essential zlib1g-dev
```

Install Bundler in your user gem directory if it is not already available:

```sh
gem install --user-install bundler
export PATH="$(ruby -r rubygems -e 'puts Gem.user_dir')/bin:$PATH"
```

Add the export line to `~/.bashrc` to retain it in future Bash sessions.
Check the installation with `ruby --version` and `bundle --version`.

### Install site dependencies

From the repository root, create a local `Gemfile` if you do not already have one:

```ruby
source 'https://rubygems.org'
gem 'github-pages', group: :jekyll_plugins
gem 'webrick'
```

The `github-pages` gem supplies Jekyll, `jekyll-theme-minimal`, `jekyll-feed`
and `jekyll-seo-tag`, matching the site's GitHub Pages configuration.
WEBrick provides the local HTTP server on modern Ruby installations.

```sh
bundle config set --local path vendor/bundle
bundle install
```

The Gemfile, lockfile, local Bundler configuration and installed gems are
already excluded by `.gitignore`.

### Run locally

```sh
bundle exec jekyll serve
```

Open http://localhost:4000/ in your browser. To generate the static site
without starting a server, run `bundle exec jekyll build`. Output goes into
`_site/`.

Node.js and npm are not required to serve the existing site; rebuilding the
separate gptchum application is a different workflow.
