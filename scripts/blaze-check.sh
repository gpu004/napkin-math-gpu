#!/bin/sh
blaze=${1:-blaze}
blaze_could_not_check_everything=2

"$blaze" check
status=$?
if [ "$status" -eq "$blaze_could_not_check_everything" ]; then
  echo "::warning title=Blaze is incomplete::No errors in what Blaze could check. The 'not checked' lines in the log name the rest; ci.yml's check covers all of it."
  exit 0
fi
exit "$status"
