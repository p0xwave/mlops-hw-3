#!/bin/sh
set -eu
umask 077
set -C
{
echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
echo "INTERNAL_KEY=$(openssl rand -hex 24)"
printf 'TOKENS={"alice":"%s","anton":"%s","boris":"%s","olga":"%s"}\n' "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" "$(openssl rand -hex 24)"
} > .env
