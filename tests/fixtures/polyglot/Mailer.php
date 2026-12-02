<?php
namespace App\Mail;

use App\Models\User;
use App\Contracts\Sender as SenderContract;
require_once 'helpers.php';

/**
 * Sends mail.
 */
class Mailer extends BaseMailer implements SenderContract
{
    public function send(User $user, string $body): bool
    {
        $msg = $this->render($body);
        Queue::push(new Message($msg));
        return deliver($user->email, $msg);
    }

    abstract protected function render(string $body): string;
}

interface Renderable {}

function deliver($to, $msg) {
    return true;
}
